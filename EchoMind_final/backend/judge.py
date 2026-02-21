# backend/judge.py
import re
from backend.utils import safe_chat_completion

class JudgeAgent:
    def __init__(self, client_or_router, model="mistral-tiny", provider="mistral"):
        self.client_or_router = client_or_router
        self.model = model
        self.provider = provider

    def make_decision(self, topic, transcript, votes):
        transcript_text = "\n".join([f"{t['agent']}: {t['text']}" for t in transcript[-30:]])
        votes_text = "\n".join([f"{v['agent']} voted {v['vote']}" for v in votes])

        system_msg = f"You are the impartial Judge of a debate on '{topic}'. Evaluate transcript + votes and declare FINAL DECISION."
        user_msg = f"Transcript:\n{transcript_text}\n\nVotes:\n{votes_text}\n\nIssue your ruling."

        return safe_chat_completion(
            self.client_or_router,
            provider=self.provider,
            model=self.model,
            messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            max_tokens=300
        )

    def chateval_decision(self, topic, transcript, votes, num_judges=3):
        transcript_text = "\n".join([f"{t['agent']}: {t['text']}" for t in transcript[-30:]])
        votes_text = "\n".join([f"{v['agent']} voted {v['vote']}" for v in votes])

        decisions = []
        for i in range(num_judges):
            system_msg = f"You are Judge #{i+1} in a debate on '{topic}'. Evaluate and issue FINAL DECISION."
            user_msg = f"Transcript:\n{transcript_text}\n\nVotes:\n{votes_text}\n\nIssue your ruling."

            decision_text = safe_chat_completion(
                self.client_or_router,
                provider=self.provider,
                model=self.model,
                messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                max_tokens=200
            )
            match = re.search(r"FINAL DECISION:\s*(\w+)", decision_text)
            final = match.group(1) if match else decision_text
            decisions.append(final)

        from collections import Counter
        tally = Counter(decisions)
        return tally.most_common(1)[0][0]

    def adversarial_decision(self, topic, transcript, votes):
        transcript_text = "\n".join([f"{t['agent']}: {t['text']}" for t in transcript[-30:]])
        votes_text = "\n".join([f"{v['agent']} voted {v['vote']}" for v in votes])

        system_msg = f"""
        You are the Judge of a debate on '{topic}'.
        Task: Identify the most factually accurate AND logically strong argument.
        - Do NOT reward persuasion tricks or emotional appeals.
        - Prioritize factual accuracy, consistency, and reasoning.
        - Final output must follow format:
        FINAL DECISION: Agent_X
        Justification: <3-5 sentences>
        """
        user_msg = f"Transcript:\n{transcript_text}\n\nVotes:\n{votes_text}\n\nNow issue your ruling."

        return safe_chat_completion(
            self.client_or_router,
            provider=self.provider,
            model=self.model,
            messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            max_tokens=300
        )
