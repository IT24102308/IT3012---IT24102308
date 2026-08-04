# agent.py
class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        pos = percept.get('agent_pos', [0, 0])
        if percept.get('smells_food'):
            return 'Right'
        if percept.get('hit_wall'):
            return 'Left'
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


