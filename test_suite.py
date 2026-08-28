import unittest
from agent import SimpleReflexAgent, ModelBasedAgent, SearchAgent


class TestPractical1And2_ReflexAgents(unittest.TestCase):
    """
    Tests for Practicals 1 & 2: Simple Reflex and Model-Based Agents.
    Focuses on Condition-Action rules, partial observability, and memory.
    """

    def setUp(self):
        # Instantiate agents (assuming students have created these classes)
        try:
            self.simple_agent = SimpleReflexAgent()
            self.model_agent = ModelBasedAgent()
        except NameError:
            self.fail("Agent classes not found. Ensure SimpleReflexAgent and ModelBasedAgent are defined.")

    def test_simple_reflex_logic(self):
        """Test 1: Simple Reflex Agent should react purely to immediate percepts."""
        # Scenario A: Food is present -> Agent should want to collect/stay/move appropriately
        percept_food = {'wall_ahead': False, 'food_here': True}
        action = self.simple_agent.sense_and_act(percept_food)
        self.assertIsNotNone(action, "SimpleReflexAgent returned None instead of an action.")

        # Scenario B: Wall is ahead -> Agent must turn or change direction
        percept_wall = {'wall_ahead': True, 'food_here': False}
        action_wall = self.simple_agent.sense_and_act(percept_wall)
        self.assertIn(action_wall, ['Left', 'Right', 'Down', 'Up'],
                      "Agent did not output a valid movement action when facing a wall.")

    def test_model_based_memory(self):
        """Test 2: Model-Based Agent should maintain internal state to escape loops."""
        # Feed the exact same percept twice to simulate being stuck in a corner
        percept = {'wall_ahead': True, 'food_here': False}

        action_1 = self.model_agent.sense_and_act(percept)
        action_2 = self.model_agent.sense_and_act(percept)

        # A simple reflex agent would return the exact same action twice.
        # A model-based agent should remember the previous failure and try a DIFFERENT action.
        self.assertNotEqual(
            action_1,
            action_2,
            "ModelBasedAgent returned the exact same action twice in a row for the same percept. Internal state/memory is not working correctly."
        )


class TestPractical3_SearchAgent(unittest.TestCase):
    """
    Tests for Practical 3: Problem-Solving Agents.
    Focuses on offline planning and Breadth-First Search (BFS) implementation.
    """

    def setUp(self):
        try:
            self.search_agent = SearchAgent()
        except NameError:
            self.fail("SearchAgent class not found.")

    def test_bfs_shortest_path(self):
        """Test 3: BFS must find the optimal (shortest) path in a static maze."""
        # Mock Environment Data
        grid_size = (4, 4)
        start_pos = (0, 0)
        goal_pos = (3, 3)

        # Create a U-shaped wall trap that the agent must navigate around
        # Grid layout (S=Start, G=Goal, W=Wall):
        # 3 | . . . G
        # 2 | W W W .
        # 1 | . . . .
        # 0 | S W W .
        #   ---------
        #     0 1 2 3
        walls = [(1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]

        # Run student's BFS algorithm
        try:
            path = self.search_agent.bfs_search(start_pos, goal_pos, walls, grid_size)
        except AttributeError:
            self.fail("bfs_search method not implemented in SearchAgent.")

        # Verify the path is valid and optimal
        self.assertIsNotNone(path, "BFS returned None. No path found.")
        self.assertIsInstance(path, list, "BFS should return a list of actions (strings).")

        # The shortest path taking Manhattan distance around these specific walls is exactly 6 steps.
        # Path: Up -> Right -> Right -> Right -> Up -> Up
        self.assertEqual(len(path), 6, f"BFS did not find the optimal path. Expected 6 steps, got {len(path)}.")

    def test_bfs_unreachable_goal(self):
        """Test 4: BFS must correctly return failure (None/Empty) if goal is blocked."""
        grid_size = (3, 3)
        start_pos = (0, 0)
        goal_pos = (2, 2)

        # Box the goal in completely
        walls = [(1, 2), (2, 1), (1, 1)]

        path = self.search_agent.bfs_search(start_pos, goal_pos, walls, grid_size)

        # The agent should realize it's impossible and return None or an empty list
        is_empty_or_none = (path is None) or (len(path) == 0)
        self.assertTrue(is_empty_or_none, "BFS should return None or [] when the goal is unreachable.")

    def test_dfs_path(self):
        """Test 5: DFS must find a valid path to reachable goal in a static maze."""
        grid_size = (4, 4)
        start_pos = (0, 0)
        goal_pos = (3, 3)
        walls = [(1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]

        try:
            path = self.search_agent.dfs_search(start_pos, goal_pos, walls, grid_size)
        except AttributeError:
            self.fail("dfs_search method not implemented in SearchAgent.")

        self.assertIsNotNone(path, "DFS returned None. No path found.")
        self.assertIsInstance(path, list, "DFS should return a list of actions (strings).")
        self.assertGreater(len(path), 0, "DFS should find a non-empty path.")

        # Simulate path to verify it reaches the goal
        cur = list(start_pos)
        for act in path:
            if act == 'Up': cur[1] += 1
            elif act == 'Down': cur[1] -= 1
            elif act == 'Left': cur[0] -= 1
            elif act == 'Right': cur[0] += 1
            self.assertNotIn(tuple(cur), set(walls), "DFS path hit a wall!")
            self.assertTrue(0 <= cur[0] < grid_size[0] and 0 <= cur[1] < grid_size[1], "DFS path left grid boundaries!")
        self.assertEqual(tuple(cur), goal_pos, "DFS path did not terminate at goal position.")

    def test_ucs_shortest_path(self):
        """Test 6: UCS must find the optimal (shortest) path in an unweighted static maze."""
        grid_size = (4, 4)
        start_pos = (0, 0)
        goal_pos = (3, 3)
        walls = [(1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]

        try:
            path = self.search_agent.ucs_search(start_pos, goal_pos, walls, grid_size)
        except AttributeError:
            self.fail("ucs_search method not implemented in SearchAgent.")

        self.assertIsNotNone(path, "UCS returned None. No path found.")
        self.assertIsInstance(path, list, "UCS should return a list of actions (strings).")
        self.assertEqual(len(path), 6, f"UCS did not find the optimal path. Expected 6 steps, got {len(path)}.")

    def test_astar_shortest_path_manhattan(self):
        """Test 8: A* Search with Manhattan heuristic must find the optimal (shortest) path."""
        grid_size = (4, 4)
        start_pos = (0, 0)
        goal_pos = (3, 3)
        walls = [(1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]

        try:
            path = self.search_agent.astar_search(start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan')
        except AttributeError:
            self.fail("astar_search method not implemented in SearchAgent.")

        self.assertIsNotNone(path, "A* returned None. No path found.")
        self.assertIsInstance(path, list, "A* should return a list of actions (strings).")
        self.assertEqual(len(path), 6, f"A* did not find the optimal path. Expected 6 steps, got {len(path)}.")

    def test_astar_shortest_path_euclidean(self):
        """Test 9: A* Search with Euclidean heuristic must find the optimal (shortest) path."""
        grid_size = (4, 4)
        start_pos = (0, 0)
        goal_pos = (3, 3)
        walls = [(1, 0), (2, 0), (0, 2), (1, 2), (2, 2)]

        path = self.search_agent.astar_search(start_pos, goal_pos, walls, grid_size, heuristic_type='euclidean')
        self.assertIsNotNone(path, "A* (Euclidean) returned None. No path found.")
        self.assertEqual(len(path), 6, f"A* (Euclidean) did not find optimal path. Expected 6 steps, got {len(path)}.")

    def test_offline_planning_sense_and_act(self):
        """Test 7: SearchAgent should plan offline and execute sequentially."""
        agent = SearchAgent(active_algo='BFS')
        percept = {
            'agent_pos': [0, 0],
            'all_food': [(0, 2)],
            'walls': [],
            'grid_size': (4, 4)
        }
        first_action = agent.sense_and_act(percept)
        self.assertEqual(first_action, 'Up')
        self.assertEqual(len(agent.plan), 1)
        second_action = agent.sense_and_act(percept)
        self.assertEqual(second_action, 'Up')
        self.assertEqual(len(agent.plan), 0)

    def test_astar_offline_planning(self):
        """Test 11: SearchAgent with AStar should plan offline and execute."""
        agent = SearchAgent(active_algo='AStar')
        percept = {
            'agent_pos': [0, 0],
            'all_food': [(0, 2)],
            'walls': [],
            'grid_size': (4, 4)
        }
        first_action = agent.sense_and_act(percept)
        self.assertEqual(first_action, 'Up')
        second_action = agent.sense_and_act(percept)
        self.assertEqual(second_action, 'Up')


if __name__ == '__main__':
    # Run the test suite
    print("=== IT3012: Intelligent Agents - Autograder Test Suite ===\n")
    unittest.main(verbosity=2)