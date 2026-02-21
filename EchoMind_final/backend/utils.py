# backend/utils.py
import os, json, csv, datetime, time, random
from typing import Any, Dict, List, Optional
import networkx as nx

UTILS_DIR = "exports"
os.makedirs(UTILS_DIR, exist_ok=True)

def safe_chat_completion(
    client_or_router,
    *,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 300,
    temperature: Optional[float] = None,
    max_retries: int = 6,
    provider: Optional[str] = None,
) -> str:
    """
    If provider is given, assume client_or_router is LLMRouter and call router.chat().
    Else, assume OpenAI-compatible client and call chat.completions.create().
    Retries on common transient errors (429/5xx/timeouts).
    """
    base_delay = 0.8
    for attempt in range(max_retries):
        try:
            if provider:
                # Route via LLMRouter (our fake router always uses Mistral)
                return client_or_router.chat(
                    provider=provider,
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            else:
                # Back-compat: direct OpenAI-compatible client
                resp = client_or_router.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, temperature=temperature
                )
                return resp.choices[0].message.content.strip()

        except Exception as e:
            msg = (getattr(e, "message", None) or str(e)).lower()
            transient = ("429", "rate limit", "capacity", "service_tier_capacity_exceeded",
                         "temporarily", "overloaded", "timeout", "timed out", "502", "503", "504")
            if any(t in msg for t in transient) and attempt < max_retries - 1:
                sleep_s = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                time.sleep(sleep_s)
                continue
            raise


class Utils:
    @staticmethod
    def save_json(data, filename):
        path = os.path.join(UTILS_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path

    @staticmethod
    def save_csv(data, filename, headers=None):
        path = os.path.join(UTILS_DIR, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if headers:
                writer.writerow(headers)
            for row in data:
                writer.writerow(row)
        return path

    @staticmethod
    def export_graphml(transcript, filename="debate.graphml"):
        G = nx.DiGraph()
        for i in range(1, len(transcript)):
            prev_agent = transcript[i - 1]["agent"]
            curr_agent = transcript[i]["agent"]
            G.add_edge(prev_agent, curr_agent, text=transcript[i]["text"])
        path = os.path.join(UTILS_DIR, filename)
        nx.write_graphml(G, path)
        return path

    @staticmethod
    def log_session(topic, agents, transcript, votes, decision):
        log = {
            "topic": topic,
            "agents": [a.name for a in agents],
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "transcript_len": len(transcript),
            "votes": votes,
            "final_decision": decision
        }
        filename = f"log_{int(datetime.datetime.utcnow().timestamp())}.json"
        return Utils.save_json(log, filename)

    @staticmethod
    def pretty_print_transcript(transcript):
        print("\n--- Debate Transcript ---")
        for t in transcript:
            print(f"[{t['agent']}] {t['text']}")

    @staticmethod
    def pretty_print_votes(votes):
        print("\n--- Votes ---")
        for v in votes:
            print(f"{v['agent']} → {v['vote']} | {v['text']}")
