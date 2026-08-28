# agent.py
from collections import deque
import heapq
import math


class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('smells_food'):
            return 'Right'
        if percept.get('hit_wall'):
            return 'Left'
        if percept.get('smells_toxin'):
            return 'Down'
        return self.actions_pool[0]


class SimpleReflexAgent:
    """Choose an action using only the current percept."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('food_here'):
            return 'Right'
        if percept.get('wall_ahead'):
            return 'Left'
        return 'Up'


class ModelBasedAgent:
    """Use a small amount of memory to avoid repeating the same failed action."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']
        self.last_action = None

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('wall_ahead'):
            preferred = 'Left' if self.last_action != 'Left' else 'Right'
        elif percept.get('food_here'):
            preferred = 'Right'
        else:
            preferred = 'Up'

        if self.last_action == preferred:
            for action in self.actions_pool:
                if action != preferred:
                    preferred = action
                    break

        self.last_action = preferred
        return preferred


class SearchAgent:
    """
    Goal-Based / Planning Agent implementing:
    - Uninformed Search: BFS, DFS, UCS
    - Informed Search: A* Search with Manhattan / Euclidean Heuristics
    """

    def __init__(self, active_algo: str = 'AStar'):
        self.plan = []
        self.active_algo = active_algo  # 'BFS', 'DFS', 'UCS', 'AStar'

    def manhattan_distance(self, pos, goal) -> int:
        """
        Calculate Manhattan distance: h(n) = |x1 - x2| + |y1 - y2|
        Admissible for 4-way movement grids.
        """
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal) -> float:
        """
        Calculate Euclidean distance: h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        Straight-line distance metric.
        """
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def _get_heuristic(self, pos, goal, heuristic_type: str = 'manhattan') -> float:
        """Helper to invoke the chosen heuristic function."""
        if heuristic_type.lower() == 'euclidean':
            return self.euclidean_distance(pos, goal)
        return self.manhattan_distance(pos, goal)

    def _get_neighbors(self, pos, walls_set, grid_size):
        """Helper to generate valid adjacent coordinate transitions and actions."""
        width, height = grid_size
        directions = [
            ('Up', (0, 1)),
            ('Right', (1, 0)),
            ('Down', (0, -1)),
            ('Left', (-1, 0))
        ]
        neighbors = []
        for action, (dx, dy) in directions:
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls_set:
                neighbors.append((action, (nx, ny)))
        return neighbors

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Breadth-First Search (BFS) using a FIFO queue (deque.popleft()).
        Explores the shallowest nodes first, guaranteeing shortest paths in unweighted graphs.
        """
        start = tuple(start_pos)
        goal = tuple(goal_pos)
        walls_set = set(tuple(w) for w in walls)

        if start == goal:
            return []

        # FIFO Queue holds tuples of (current_position, path_of_actions)
        queue = deque([(start, [])])
        reached = {start}

        while queue:
            current, path = queue.popleft()

            if current == goal:
                return path

            for action, next_pos in self._get_neighbors(current, walls_set, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    queue.append((next_pos, path + [action]))

        return []

    def dfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Depth-First Search (DFS) using a LIFO stack (list.pop()).
        Explores the deepest nodes first. A reached set prevents cycles and infinite loops.
        """
        start = tuple(start_pos)
        goal = tuple(goal_pos)
        walls_set = set(tuple(w) for w in walls)

        if start == goal:
            return []

        # LIFO Stack holds tuples of (current_position, path_of_actions)
        stack = [(start, [])]
        reached = {start}

        while stack:
            current, path = stack.pop()

            if current == goal:
                return path

            for action, next_pos in self._get_neighbors(current, walls_set, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    stack.append((next_pos, path + [action]))

        return []

    def ucs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Uniform-Cost Search (UCS) using a Priority Queue (heapq.heappop/heappush).
        Expands nodes ordered by lowest cumulative path cost g(n).
        """
        start = tuple(start_pos)
        goal = tuple(goal_pos)
        walls_set = set(tuple(w) for w in walls)

        if start == goal:
            return []

        counter = 0
        frontier = [(0, counter, start, [])]
        cost_so_far = {start: 0}

        while frontier:
            cost, _, current, path = heapq.heappop(frontier)

            if current == goal:
                return path

            if cost > cost_so_far.get(current, float('inf')):
                continue

            for action, next_pos in self._get_neighbors(current, walls_set, grid_size):
                new_cost = cost + 1
                if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                    cost_so_far[next_pos] = new_cost
                    counter += 1
                    heapq.heappush(frontier, (new_cost, counter, next_pos, path + [action]))

        return []

    def astar_search(self, start_pos, goal_pos, walls, grid_size, heuristic_type: str = 'manhattan'):
        """
        A* Search evaluating nodes using f(n) = g(n) + h(n).
        - g(n): exact cost from start to current node
        - h(n): heuristic estimate from current node to goal
        Prioritizes nodes with lowest f(n) using a Priority Queue.
        """
        start = tuple(start_pos)
        goal = tuple(goal_pos)
        walls_set = set(tuple(w) for w in walls)

        if start == goal:
            return []

        # Initialize Priority Queue and reached states set
        frontier = []
        reached_states = set()

        # Initial node: g(start) = 0, h(start) = heuristic(start, goal)
        g_start = 0
        h_start = self._get_heuristic(start, goal, heuristic_type)
        f_start = g_start + h_start

        # Tuple structure: (f_cost, counter, g_cost, current_pos, path_taken)
        counter = 0
        heapq.heappush(frontier, (f_start, counter, g_start, start, []))
        best_g = {start: 0}

        while frontier:
            f_cost, _, g_cost, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal:
                return path_taken

            if current_pos in reached_states:
                continue

            reached_states.add(current_pos)

            for action, next_pos in self._get_neighbors(current_pos, walls_set, grid_size):
                if next_pos not in reached_states:
                    g_new = g_cost + 1
                    if next_pos not in best_g or g_new < best_g[next_pos]:
                        best_g[next_pos] = g_new
                        h_new = self._get_heuristic(next_pos, goal, heuristic_type)
                        f_new = g_new + h_new
                        counter += 1
                        heapq.heappush(frontier, (f_new, counter, g_new, next_pos, path_taken + [action]))

        return []

    def sense_and_act(self, percept: dict) -> str:
        """
        Sense the environment and execute the offline plan step-by-step.
        Re-plans toward the closest food pellet when the current plan is exhausted.
        Supports BFS, DFS, UCS, and AStar.
        """
        if not self.plan:
            all_food = percept.get('all_food', [])
            agent_pos = tuple(percept.get('agent_pos', (0, 0)))
            walls = percept.get('walls', [])
            grid_size = percept.get('grid_size', (10, 10))

            if all_food:
                # Find closest food pellet using Manhattan distance
                closest_food = min(
                    all_food,
                    key=lambda f: self.manhattan_distance(agent_pos, f)
                )

                # Execute matching search algorithm
                if self.active_algo == 'BFS':
                    self.plan = self.bfs_search(agent_pos, closest_food, walls, grid_size)
                elif self.active_algo == 'DFS':
                    self.plan = self.dfs_search(agent_pos, closest_food, walls, grid_size)
                elif self.active_algo == 'UCS':
                    self.plan = self.ucs_search(agent_pos, closest_food, walls, grid_size)
                elif self.active_algo in ['AStar', 'A*', 'astar']:
                    self.plan = self.astar_search(agent_pos, closest_food, walls, grid_size, heuristic_type='manhattan')
                else:
                    self.plan = self.astar_search(agent_pos, closest_food, walls, grid_size, heuristic_type='manhattan')

        if self.plan:
            return self.plan.pop(0)

        return None
