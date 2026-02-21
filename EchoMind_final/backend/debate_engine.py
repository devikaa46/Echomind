# backend/debate_engine.py
class DebateEngine:
    def __init__(self, agents, client_or_router, rounds=3, memory_enabled=True):
        self.agents = agents
        self.client_or_router = client_or_router  # can be router or raw client
        self.rounds = rounds
        self.memory_enabled = memory_enabled

    def run(self, topic):
        transcript = []
        for r in range(self.rounds):
            for agent in self.agents:
                text = agent.speak(self.client_or_router, topic, transcript, memory_enabled=self.memory_enabled)
                turn = {"agent": agent.name, "role": agent.role, "text": text, "round": r+1}
                transcript.append(turn)
        return transcript

    def run_streaming(self, topic):
        transcript = []
        for r in range(self.rounds):
            for agent in self.agents:
                text = agent.speak(self.client_or_router, topic, transcript, memory_enabled=self.memory_enabled)
                turn = {"agent": agent.name, "role": agent.role, "text": text, "round": r + 1}
                transcript.append(turn)
                yield turn
