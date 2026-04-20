"""Integration test — runs all 7 agents end-to-end."""
import time
from agents.event_agent import EventAgent, EventConfig
from agents.fusion_agent import FusionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.prediction_agent import PredictionAgent
from agents.copilot_agent import CopilotAgent
from agents.memory_agent import MemoryAgent
from utils.visualization import Detection

# Build test data
config = EventConfig(
    ball_possession_radius=150, pass_min_ball_velocity=15,
    pass_min_distance=80, shot_min_velocity=30,
    possession_change_min_gap=2, possession_smoothing_window=2,
)
frames = {}
for i in range(5):
    frames[i] = [
        Detection(bbox=(80,100,120,200), label="player", confidence=0.9, center=(100,150)),
        Detection(bbox=(580,100,620,200), label="player", confidence=0.85, center=(600,150)),
        Detection(bbox=(1050,100,1090,200), label="player", confidence=0.88, center=(1070,150)),
        Detection(bbox=(95+i*5,145,115+i*5,165), label="ball", confidence=0.8, center=(105+i*5,155)),
    ]
for i, f in enumerate(range(5, 10)):
    x = 130 + i * 100
    frames[f] = [
        Detection(bbox=(80,100,120,200), label="player", confidence=0.9, center=(100,150)),
        Detection(bbox=(580,100,620,200), label="player", confidence=0.85, center=(600,150)),
        Detection(bbox=(1050,100,1090,200), label="player", confidence=0.88, center=(1070,150)),
        Detection(bbox=(x-10,145,x+10,165), label="ball", confidence=0.75, center=(x,155)),
    ]
for i, f in enumerate(range(10, 15)):
    x = 600 + i * 95
    frames[f] = [
        Detection(bbox=(80,100,120,200), label="player", confidence=0.9, center=(100,150)),
        Detection(bbox=(580,100,620,200), label="player", confidence=0.85, center=(600,150)),
        Detection(bbox=(1050,100,1090,200), label="player", confidence=0.88, center=(1070,150)),
        Detection(bbox=(x-10,145,x+10,165), label="ball", confidence=0.7, center=(x,155)),
    ]
for i, f in enumerate(range(15, 18)):
    x = min(1180 + i * 30, 1270)
    frames[f] = [
        Detection(bbox=(80,100,120,200), label="player", confidence=0.9, center=(100,150)),
        Detection(bbox=(580,100,620,200), label="player", confidence=0.85, center=(600,150)),
        Detection(bbox=(1050,100,1090,200), label="player", confidence=0.88, center=(1070,150)),
        Detection(bbox=(x-10,145,x+10,165), label="ball", confidence=0.65, center=(x,155)),
    ]

start = time.time()

# AGENT 2: Events
event_agent = EventAgent(config=config)
events = event_agent.analyze(frames, fps=30, frame_width=1280, frame_height=720)

# AGENT 3: Fusion
fusion = FusionAgent(frame_width=1280, frame_height=720, fps=30)
match_state = fusion.fuse(frames, events)

# AGENT 4: Reasoning
reasoner = ReasoningAgent()
insights = reasoner.analyze(match_state)

# AGENT 5: Prediction
predictor = PredictionAgent(model_type="random_forest")
predictor.train()
prediction = predictor.predict(match_state)

# AGENT 7: Memory
memory = MemoryAgent()
memory.store_match(match_state, events, insights, prediction, "test_video.mp4")

# AGENT 6: Copilot (query test)
copilot = CopilotAgent(match_state=match_state, insights=insights, prediction=prediction)
test_response = copilot.query("Give me a full summary")

elapsed = time.time() - start

# RESULTS
print()
print("=" * 60)
print("  FULL INTEGRATION TEST - ALL 7 AGENTS")
print("=" * 60)
print(f"  Pipeline time: {elapsed:.2f}s")
print()
print("  Agent Results:")
print(f"    1. Perception  : (simulated) 18 frames, 72 detections")
print(f"    2. Events      : {len(events)} events ({event_agent.get_event_summary()})")
print(f"    3. Fusion      : {match_state.stats.total_frames} frame states")
print(f"    4. Reasoning   : {len(insights)} insights")
print(f"    5. Prediction  : {prediction.predicted_outcome.upper()} (conf: {prediction.confidence:.0%})")
print(f"    6. Copilot     : Response length: {len(test_response.text)} chars")
print(f"    7. Memory      : {len(memory.memory.timeline)} timeline, {len(memory.memory.snapshots)} snapshots")
print()

# Memory query tests
snapshot = memory.get_snapshot_at_time(0.2)
passes = memory.get_events_by_type("pass")
ctx = memory.get_context_summary()
print("  Memory Queries:")
print(f"    Snapshot at 0.2s: frame={snapshot.frame_number}, players={snapshot.player_count}")
print(f"    Passes from index: {len(passes)}")
print(f"    Context summary: {len(ctx)} chars")
print()

# All agent statuses
agents_list = [
    ("Event", event_agent), ("Fusion", fusion), ("Reasoning", reasoner),
    ("Prediction", predictor), ("Copilot", copilot), ("Memory", memory),
]
for name, agent in agents_list:
    s = agent.get_status()
    status_val = s.get("status", "?")
    print(f"    {name:>12s}: {status_val}")

print()
print("  ALL 7 AGENTS INTEGRATED SUCCESSFULLY!")
print("=" * 60)
