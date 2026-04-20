"""
AI Tactical Analyst + Conversational Copilot
==============================================
FIFA 2026 World Cup Edition

Main entry point — FULL PIPELINE (All 7 Agents)

Pipeline:
    Video → Perception → Events → Fusion → Reasoning → Prediction → Memory → Copilot

Usage:
    python main.py --video data/match.mp4
    python main.py --video data/match.mp4 --preview --max-frames 200
    python main.py --video data/match.mp4 --model-type random_forest
    python main.py --video data/match.mp4 --no-chat

Author: AI Tactical Analyst System
Version: 1.0.0 — All 7 Phases Complete
"""

import argparse
import sys
import time
from pathlib import Path

from config import PERCEPTION, PerceptionConfig, OUTPUT_DIR
from agents.perception_agent import PerceptionAgent
from agents.event_agent import EventAgent
from agents.fusion_agent import FusionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.prediction_agent import PredictionAgent
from agents.copilot_agent import CopilotAgent
from agents.memory_agent import MemoryAgent
from utils.logger import setup_logger
from utils.video_utils import VideoProcessor

logger = setup_logger("Main")


BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   🏟️  AI TACTICAL ANALYST                                ║
║   ⚽ Conversational Copilot for Football                 ║
║   🏆 FIFA 2026 World Cup Edition                         ║
║                                                          ║
║   Multi-Agent System v1.0                                ║
║   ─────────────────────────────────────────              ║
║   Agent 1: Perception   (YOLOv8)                         ║
║   Agent 2: Events       (Rule-based detection)           ║
║   Agent 3: Fusion       (Data unification)               ║
║   Agent 4: Reasoning    (Tactical insights)              ║
║   Agent 5: Prediction   (ML win probability)             ║
║   Agent 6: Copilot      (Conversational AI)              ║
║   Agent 7: Memory       (Timeline persistence)           ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="AI Tactical Analyst — Full 7-Agent Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video data/match.mp4
  python main.py --video data/match.mp4 --preview --max-frames 200
  python main.py --video data/match.mp4 --model-type random_forest --no-chat
        """,
    )

    # Video input
    parser.add_argument("--video", "-v", type=str, default=None,
                        help="Path to football match video file.")

    # Perception config
    parser.add_argument("--model", type=str, default="models/yolov8n.pt",
                        help="YOLOv8 model variant (default: models/yolov8n.pt).")
    parser.add_argument("--confidence", "-c", type=float, default=0.35,
                        help="Detection confidence threshold (default: 0.35).")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda", "mps"],
                        help="Inference device (default: cpu).")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Max frames to process. 0 = all.")
    parser.add_argument("--frame-skip", type=int, default=2,
                        help="Process every Nth frame (default: 2).")
    parser.add_argument("--preview", action="store_true",
                        help="Show live preview window.")

    # Prediction config
    parser.add_argument("--model-type", type=str, default="random_forest",
                        choices=["logistic", "random_forest"],
                        help="ML model type (default: random_forest).")

    # Output config
    parser.add_argument("--output-dir", type=str, default=None,
                        help=f"Output directory (default: {OUTPUT_DIR}).")
    parser.add_argument("--no-chat", action="store_true",
                        help="Skip interactive Copilot chat after analysis.")

    return parser.parse_args()


def find_sample_video() -> str:
    """Search for a sample video in the data directory."""
    data_dir = Path("data")
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}

    if data_dir.exists():
        for f in data_dir.iterdir():
            if f.suffix.lower() in video_extensions:
                logger.info(f"Found sample video: {f}")
                return str(f)

    raise FileNotFoundError(
        "No video file found!\n"
        "  python main.py --video <path_to_video.mp4>\n"
        "Or place a football match video in the 'data/' directory."
    )


def print_agent_status(agents: dict) -> None:
    """Print status of all agents."""
    print("\n  🤖 Agent Status:")
    print("  " + "─" * 50)
    for name, agent in agents.items():
        status = agent.get_status()
        state = status.get("status", "unknown")
        icon = "✅" if state in ("ready", "fused", "analyzed", "trained", "loaded") else "⏳"
        print(f"    {icon} {name:>20s} : {state}")
    print("  " + "─" * 50)


def main() -> None:
    """Main entry point — Full 7-Agent Pipeline."""

    print(BANNER)

    args = parse_args()
    pipeline_start = time.time()

    # Find or validate video
    video_path = args.video
    if video_path is None:
        try:
            video_path = find_sample_video()
        except FileNotFoundError as e:
            logger.error(str(e))
            sys.exit(1)
    elif not Path(video_path).exists():
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)

    output_dir = args.output_dir or str(OUTPUT_DIR)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # AGENT 1: PERCEPTION
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  ▶ Agent 1: PERCEPTION (YOLOv8 Object Detection)")
    print("─" * 60)

    perception_config = PerceptionConfig(
        model_name=args.model,
        confidence_threshold=args.confidence,
        device=args.device,
        max_frames=args.max_frames,
        frame_skip=args.frame_skip,
        show_preview=args.preview,
    )

    perception = PerceptionAgent(config=perception_config)
    all_detections = perception.process_video(
        video_path=video_path, output_dir=output_dir,
    )

    # Get video metadata
    video_proc = VideoProcessor(video_path)
    video_fps = video_proc.metadata.fps
    video_width = video_proc.metadata.width
    video_height = video_proc.metadata.height
    video_proc.release()

    total_dets = sum(len(d) for d in all_detections.values())
    print(f"\n  ✅ Perception: {len(all_detections)} frames → {total_dets} detections")

    # ═══════════════════════════════════════════════════════════
    # AGENT 2: EVENT DETECTION
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  ▶ Agent 2: EVENT DETECTION (Pass / Shot / Possession)")
    print("─" * 60)

    event_agent = EventAgent()
    events = event_agent.analyze(
        all_detections=all_detections,
        fps=video_fps,
        frame_width=video_width,
        frame_height=video_height,
    )
    event_agent.save_events(str(Path(output_dir) / "events.json"))

    print(f"\n  ✅ Events: {len(events)} events detected")

    # ═══════════════════════════════════════════════════════════
    # AGENT 3: DATA FUSION
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  ▶ Agent 3: DATA FUSION (Unified Match State)")
    print("─" * 60)

    fusion = FusionAgent(
        frame_width=video_width,
        frame_height=video_height,
        fps=video_fps,
    )
    match_state = fusion.fuse(all_detections, events)
    fusion.save_match_state(str(Path(output_dir) / "match_state.json"))

    stats = match_state.stats
    print(f"\n  ✅ Fusion: Match state built ({stats.total_frames} frames)")

    # ═══════════════════════════════════════════════════════════
    # AGENT 4: TACTICAL REASONING
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  ▶ Agent 4: TACTICAL REASONING (10 Analyzers)")
    print("─" * 60)

    reasoner = ReasoningAgent()
    insights = reasoner.analyze(match_state)
    reasoner.save_insights(str(Path(output_dir) / "insights.json"))

    print(f"\n  ✅ Reasoning: {len(insights)} tactical insights generated")

    # ═══════════════════════════════════════════════════════════
    # AGENT 5: PREDICTION
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print(f"  ▶ Agent 5: PREDICTION ({args.model_type})")
    print("─" * 60)

    predictor = PredictionAgent(model_type=args.model_type)
    predictor.train()
    prediction = predictor.predict(match_state)
    predictor.save_model()
    predictor.save_prediction(prediction, str(Path(output_dir) / "prediction.json"))

    print(f"\n  ✅ Prediction: {prediction.predicted_outcome.upper()} "
          f"(W:{prediction.win_probability:.0%} "
          f"D:{prediction.draw_probability:.0%} "
          f"L:{prediction.loss_probability:.0%})")

    # ═══════════════════════════════════════════════════════════
    # AGENT 7: MEMORY (stores everything)
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  ▶ Agent 7: MEMORY (Timeline & Persistence)")
    print("─" * 60)

    memory = MemoryAgent()
    memory.store_match(
        match_state=match_state,
        events=events,
        insights=insights,
        prediction=prediction,
        video_path=video_path,
    )
    memory.save_session(str(Path(output_dir) / "memory.json"))

    print(f"\n  ✅ Memory: {len(memory.memory.timeline)} timeline entries stored")

    # ═══════════════════════════════════════════════════════════
    # PIPELINE SUMMARY
    # ═══════════════════════════════════════════════════════════
    pipeline_elapsed = time.time() - pipeline_start

    print("\n" + "═" * 60)
    print("  📊 PIPELINE SUMMARY")
    print("═" * 60)
    print(f"  Video              : {Path(video_path).name}")
    print(f"  Resolution         : {video_width}x{video_height} @ {video_fps:.0f} FPS")
    print(f"  Frames processed   : {len(all_detections)}")
    print(f"  Total detections   : {total_dets}")
    print(f"  Events detected    : {len(events)}")
    print(f"  Insights generated : {len(insights)}")
    print(f"  Prediction         : {prediction.predicted_outcome.upper()} "
          f"({prediction.confidence:.0%} confidence)")
    print(f"  Pipeline time      : {pipeline_elapsed:.1f}s")
    print(f"  Output directory   : {output_dir}/")
    print()

    # Print all output files
    print("  📁 Output Files:")
    out_path = Path(output_dir)
    if out_path.exists():
        for f in sorted(out_path.iterdir()):
            size_kb = f.stat().st_size / 1024
            print(f"    📄 {f.name:.<40s} {size_kb:>8.1f} KB")
    print()

    # Agent status
    all_agents = {
        "Perception": perception,
        "Events": event_agent,
        "Fusion": fusion,
        "Reasoning": reasoner,
        "Prediction": predictor,
        "Memory": memory,
    }
    print_agent_status(all_agents)

    # Top insights
    print("\n  💡 Top Insights:")
    for insight in insights[:5]:
        print(f"    • {insight}")

    # Prediction
    print(f"\n  🔮 Match Prediction:")
    print(f"    🏆 Win  : {prediction.win_probability:>6.1%}  "
          f"{'█' * int(prediction.win_probability * 20)}")
    print(f"    🤝 Draw : {prediction.draw_probability:>6.1%}  "
          f"{'█' * int(prediction.draw_probability * 20)}")
    print(f"    😞 Loss : {prediction.loss_probability:>6.1%}  "
          f"{'█' * int(prediction.loss_probability * 20)}")

    print("\n" + "═" * 60)

    # ═══════════════════════════════════════════════════════════
    # AGENT 6: COPILOT (Interactive Chat)
    # ═══════════════════════════════════════════════════════════
    if not args.no_chat:
        print("\n  Launching Copilot...\n")

        copilot = CopilotAgent(
            match_state=match_state,
            insights=insights,
            prediction=prediction,
        )
        copilot.run_cli()

        # Save copilot conversation to memory
        for entry in copilot.conversation_history:
            if entry.get("role") == "user":
                memory.add_query(
                    entry.get("content", ""),
                    "",
                )

        # Re-save memory with copilot history
        memory.save_session(str(Path(output_dir) / "memory.json"))
    else:
        print("\n  Copilot skipped (--no-chat flag).")
        print('  Run without --no-chat to start interactive Q&A.\n')


if __name__ == "__main__":
    main()
