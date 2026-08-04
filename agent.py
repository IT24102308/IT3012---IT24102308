from collections import deque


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
    """Perform breadth-first search in a static grid environment."""

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        start = (start_pos[0], start_pos[1])
        goal = (goal_pos[0], goal_pos[1])
        width, height = grid_size
        wall_set = set((x, y) for x, y in walls)

        queue = deque([start])
        parents = {start: None}
        actions = {}
        directions = [('Up', (0, 1)), ('Right', (1, 0)), ('Down', (0, -1)), ('Left', (-1, 0))]

        while queue:
            current = queue.popleft()
            if current == goal:
                break

            for action, delta in directions:
                next_pos = (current[0] + delta[0], current[1] + delta[1])
                if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                    continue
                if next_pos in wall_set or next_pos in parents:
                    continue

                parents[next_pos] = current
                actions[next_pos] = action
                queue.append(next_pos)

        if goal not in parents:
            return []

        path = []
        current = goal
        while parents[current] is not None:
            previous = parents[current]
            path.append(actions[current])
            current = previous

        path.reverse()
        return path
