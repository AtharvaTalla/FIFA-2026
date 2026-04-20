"""
Conversational Copilot Agent — Fan-Friendly Edition
=====================================================
Agent 6 of the Multi-Agent System.

Speaks like a football pundit, not an engineer.
Uses team names, player names, formations, and real football vocabulary.

Input:  User query + MatchState + Insights + Prediction + MatchContext
Output: Natural language response a football fan would understand

Intent Types:
    - possession   : "Who's controlling the game?"
    - prediction    : "Who will win?"
    - tactics       : "What formation are they using?"
    - events        : "How many passes were made?"
    - stats         : "Show me the match stats"
    - insights      : "What's happening tactically?"
    - zones         : "Where are the players positioned?"
    - player        : "How is Messi playing?"
    - team          : "Tell me about Brazil"
    - lineup        : "Show me the lineup"
    - scoreline     : "What's the score?"
    - motm          : "Who's man of the match?"
    - summary       : "Give me a match summary"
    - help          : "What can you do?"
"""

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.logger import setup_logger
from agents.fusion_agent import MatchState, MatchStats
from agents.reasoning_agent import (
    ReasoningAgent,
    TacticalInsight,
    InsightCategory,
    InsightPriority,
)
from agents.prediction_agent import MatchPrediction

logger = setup_logger("CopilotAgent")


# ── Intent Classification ─────────────────────────────────────

class QueryIntent(Enum):
    """Classified intent of a user query."""

    POSSESSION = "possession"
    PREDICTION = "prediction"
    TACTICS = "tactics"
    EVENTS = "events"
    STATS = "stats"
    INSIGHTS = "insights"
    ZONES = "zones"
    PLAYER = "player"
    TEAM = "team"
    LINEUP = "lineup"
    SCORELINE = "scoreline"
    MOTM = "motm"
    SUMMARY = "summary"
    HELP = "help"
    UNKNOWN = "unknown"


# Keyword patterns for intent classification
_INTENT_PATTERNS: Dict[QueryIntent, List[str]] = {
    QueryIntent.POSSESSION: [
        r"possess", r"control", r"domina", r"ball\s+time",
        r"who\s+has", r"which\s+team", r"holding",
        r"keeping\s+the\s+ball",
    ],
    QueryIntent.PREDICTION: [
        r"predict", r"win", r"lose", r"draw", r"probabilit",
        r"chance", r"outcome", r"result", r"who\s+will",
        r"likely", r"forecast", r"gonna\s+win",
    ],
    QueryIntent.TACTICS: [
        r"tactic", r"formation", r"strateg", r"press",
        r"defend", r"attack", r"flank", r"tempo",
        r"style", r"approach", r"shape", r"playing\s+style",
        r"counter", r"high\s+line", r"park\s+the\s+bus",
    ],
    QueryIntent.EVENTS: [
        r"pass(?:es)?", r"shot", r"event", r"happen",
        r"goal(?:s)?", r"foul", r"turnover", r"how\s+many",
        r"count", r"intercept", r"cross", r"corner",
        r"free\s+kick", r"yellow", r"red\s+card",
    ],
    QueryIntent.STATS: [
        r"stat(?:s|istic)", r"number", r"metric",
        r"speed", r"distance", r"sprint",
        r"rate", r"average", r"overall",
    ],
    QueryIntent.INSIGHTS: [
        r"insight", r"analysis", r"observ", r"tell\s+me",
        r"what\s+do\s+you\s+(see|think|notice)",
        r"key\s+(finding|takeaway)", r"important",
        r"what.s\s+happening", r"breakdown",
    ],
    QueryIntent.ZONES: [
        r"zone", r"area", r"region", r"where",
        r"heatmap", r"occupan", r"pitch\s+map",
        r"left\s+wing", r"right\s+wing", r"midfield",
        r"defensive\s+third", r"attacking\s+third",
    ],
    QueryIntent.PLAYER: [
        r"player", r"how\s+is\s+\w+", r"performance\s+of",
        r"messi", r"vinicius", r"endrick", r"rodrygo",
        r"raphinha", r"neymar", r"alvarez", r"di\s*maria",
        r"fernandez", r"enzo", r"paqueta", r"guimaraes",
        r"marquinhos", r"alisson", r"romero", r"de\s*paul",
        r"individual", r"rating", r"man\s+of",
        r"best\s+player", r"worst\s+player", r"standout",
        r"mvp", r"contribution", r"#\d+",
    ],
    QueryIntent.TEAM: [
        r"brazil", r"argentina", r"about\s+the\s+team",
        r"team\s+info", r"squad", r"roster",
        r"national\s+team", r"manager", r"coach",
    ],
    QueryIntent.LINEUP: [
        r"lineup", r"line.?up", r"starting\s+eleven",
        r"starting\s+(xi|11)", r"who.s\s+playing",
        r"squad\s+list", r"players\s+list",
    ],
    QueryIntent.SCORELINE: [
        r"score", r"scoreline", r"goals?\s+scored",
        r"who\s+scored", r"scorer", r"goal\s+scorer",
        r"net\s+bul", r"finish",
    ],
    QueryIntent.MOTM: [
        r"man\s+of\s+the\s+match", r"motm", r"best\s+player",
        r"mvp", r"standout", r"star\s+player",
        r"player\s+of\s+the\s+match",
    ],
    QueryIntent.SUMMARY: [
        r"summar", r"overview", r"brief", r"recap",
        r"everything", r"full\s+report", r"overall",
        r"wrap\s+up", r"how\s+was\s+the\s+match",
    ],
    QueryIntent.HELP: [
        r"help", r"what\s+can\s+you", r"command",
        r"option", r"how\s+to", r"guide", r"menu",
        r"what\s+should\s+i\s+ask",
    ],
}


def classify_intent(query: str) -> Tuple[QueryIntent, float]:
    """
    Classify the intent of a user query using keyword matching.

    Args:
        query: User's natural language query.

    Returns:
        Tuple of (QueryIntent, confidence).
    """
    query_lower = query.lower().strip()
    scores: Dict[QueryIntent, int] = {}

    for intent, patterns in _INTENT_PATTERNS.items():
        score = 0
        for pattern in patterns:
            if re.search(pattern, query_lower):
                score += 1
        if score > 0:
            scores[intent] = score

    if not scores:
        return QueryIntent.UNKNOWN, 0.0

    best_intent = max(scores, key=scores.get)
    max_score = scores[best_intent]
    confidence = min(1.0, max_score / 3.0)

    return best_intent, confidence


# ── Response Building ──────────────────────────────────────────

@dataclass
class CopilotResponse:
    """
    Structured response from the Copilot.

    Attributes:
        text: Human-readable response text.
        intent: Classified query intent.
        confidence: Intent classification confidence.
        data: Supporting structured data.
        suggestions: Follow-up question suggestions.
    """

    text: str
    intent: QueryIntent = QueryIntent.UNKNOWN
    confidence: float = 0.0
    data: Dict[str, Any] = field(default_factory=dict)
    suggestions: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return self.text


# ── Copilot Agent ──────────────────────────────────────────────

class CopilotAgent:
    """
    Conversational Copilot: Fan-friendly AI match analyst.

    Speaks like a football pundit. Uses team names, player names,
    formations, and real football terminology.
    """

    def __init__(
        self,
        match_state: Optional[MatchState] = None,
        insights: Optional[List[TacticalInsight]] = None,
        prediction: Optional[MatchPrediction] = None,
        match_context=None,
    ) -> None:
        """
        Initialize the Copilot with analysis data.

        Args:
            match_state: MatchState from FusionAgent.
            insights: Insights from ReasoningAgent.
            prediction: Prediction from PredictionAgent.
            match_context: MatchInfo from match_context module.
        """
        self.match_state = match_state
        self.insights = insights or []
        self.prediction = prediction
        self.conversation_history: List[Dict[str, str]] = []

        # Load match context (teams, players)
        if match_context is None:
            try:
                from utils.match_context import load_match_context, generate_player_stats
                self.ctx = load_match_context()
                self.ctx = generate_player_stats(self.ctx, match_stats=getattr(match_state, 'stats', None))
            except Exception as e:
                logger.warning(f"Could not load match context: {e}")
                self.ctx = None
        else:
            self.ctx = match_context

        # Team shortcut names
        self._team_a = self.ctx.team_a.display_name if self.ctx and self.ctx.team_a else "Team A"
        self._team_b = self.ctx.team_b.display_name if self.ctx and self.ctx.team_b else "Team B"

        # Register intent handlers
        self._handlers: Dict[QueryIntent, Callable] = {
            QueryIntent.POSSESSION: self._handle_possession,
            QueryIntent.PREDICTION: self._handle_prediction,
            QueryIntent.TACTICS: self._handle_tactics,
            QueryIntent.EVENTS: self._handle_events,
            QueryIntent.STATS: self._handle_stats,
            QueryIntent.INSIGHTS: self._handle_insights,
            QueryIntent.ZONES: self._handle_zones,
            QueryIntent.PLAYER: self._handle_player,
            QueryIntent.TEAM: self._handle_team,
            QueryIntent.LINEUP: self._handle_lineup,
            QueryIntent.SCORELINE: self._handle_scoreline,
            QueryIntent.MOTM: self._handle_motm,
            QueryIntent.SUMMARY: self._handle_summary,
            QueryIntent.HELP: self._handle_help,
            QueryIntent.UNKNOWN: self._handle_unknown,
        }

        logger.info("CopilotAgent initialized")
        logger.info(f"  Match: {self.ctx.title if self.ctx else 'no context'}")
        logger.info(f"  Insights: {len(self.insights)}")
        logger.info(f"  Prediction: {'loaded' if prediction else 'none'}")

    def query(self, user_query: str) -> CopilotResponse:
        """
        Process a user query and return a response.

        Args:
            user_query: Natural language query from the user.

        Returns:
            CopilotResponse with answer text and supporting data.
        """
        # Classify intent
        intent, confidence = classify_intent(user_query)
        logger.debug(f"Intent: {intent.value} (conf: {confidence:.0%})")

        # Store in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_query,
            "intent": intent.value,
        })

        # Route to handler
        handler = self._handlers.get(intent, self._handle_unknown)
        response = handler(user_query)
        response.intent = intent
        response.confidence = confidence

        # Store response
        self.conversation_history.append({
            "role": "assistant",
            "content": response.text,
        })

        return response

    # ── Intent Handlers ────────────────────────────────────────

    def _handle_possession(self, query: str) -> CopilotResponse:
        """Handle possession-related queries."""
        if not self.match_state:
            return self._no_data_response()

        stats = self.match_state.stats
        territory = {
            "left": stats.ball_territory_left_pct,
            "right": stats.ball_territory_right_pct,
        }

        left_name = self._team_a
        right_name = self._team_b

        dominant = left_name if territory["left"] > territory["right"] else right_name
        dom_pct = max(territory["left"], territory["right"])

        lines = [
            f"⚽ **{self._team_a} vs {self._team_b} — Possession Breakdown**\n",
            f"  {left_name} is seeing {territory['left']:.0f}% of the ball",
            f"  {right_name} is seeing {territory['right']:.0f}% of the ball\n",
        ]

        if dom_pct > 60:
            lines.append(f"  🔥 {dominant} is absolutely dominating possession!")
            lines.append(f"     They're dictating the tempo and keeping the ball beautifully.")
        elif dom_pct > 55:
            lines.append(f"  📊 {dominant} has the edge in possession.")
            lines.append(f"     They're controlling the midfield battle nicely.")
        else:
            lines.append(f"  ⚖️ It's a tight contest! Both teams are battling for control.")

        # Add insight if available
        poss_insights = [
            i for i in self.insights
            if i.category == InsightCategory.POSSESSION
        ]
        if poss_insights:
            lines.append(f"\n  💬 Analyst note: {poss_insights[0].description}")

        return CopilotResponse(
            text="\n".join(lines),
            data={"territory": territory},
            suggestions=[
                "What formation are they using?",
                f"How is Messi playing?",
                "Who's going to win?",
            ],
        )

    def _handle_prediction(self, query: str) -> CopilotResponse:
        """Handle prediction-related queries."""
        if not self.prediction:
            return CopilotResponse(
                text="🔮 I haven't run the prediction model yet — check back after full analysis!",
                suggestions=["Show me the match stats", "What's the tactical breakdown?"],
            )

        p = self.prediction
        outcome_icons = {"win": "🏆", "draw": "🤝", "loss": "😞"}
        icon = outcome_icons.get(p.predicted_outcome, "❓")

        lines = [
            f"🔮 **Match Prediction — {self._team_a} vs {self._team_b}**\n",
        ]

        if p.predicted_outcome == "win":
            lines.append(f"  {icon} My prediction: {self._team_a} takes this one!")
        elif p.predicted_outcome == "draw":
            lines.append(f"  {icon} I'm calling it a DRAW — too close to call!")
        else:
            lines.append(f"  {icon} It's looking tough for {self._team_a} — {self._team_b} has the edge.")

        lines.extend([
            f"\n  📊 Probabilities:",
            f"    🏆 {self._team_a} Win  : {p.win_probability:.0%}  {'█' * int(p.win_probability * 20)}",
            f"    🤝 Draw           : {p.draw_probability:.0%}  {'█' * int(p.draw_probability * 20)}",
            f"    😞 {self._team_b} Win  : {p.loss_probability:.0%}  {'█' * int(p.loss_probability * 20)}",
            f"\n  Confidence level: {p.confidence:.0%}",
        ])

        return CopilotResponse(
            text="\n".join(lines),
            data=p.to_dict(),
            suggestions=[
                "What's the current score?",
                "Who's man of the match?",
                "Show me the key tactical insights",
            ],
        )

    def _handle_tactics(self, query: str) -> CopilotResponse:
        """Handle tactics-related queries."""
        lines = [f"🎯 **Tactical Breakdown — {self._team_a} vs {self._team_b}**\n"]

        # Formations from context
        if self.ctx:
            if self.ctx.team_a:
                lines.append(f"  {self.ctx.team_a.flag} {self.ctx.team_a.name}: Playing a {self.ctx.team_a.formation}")
                lines.append(f"     Manager: {self.ctx.team_a.manager}")
            if self.ctx.team_b:
                lines.append(f"  {self.ctx.team_b.flag} {self.ctx.team_b.name}: Playing a {self.ctx.team_b.formation}")
                lines.append(f"     Manager: {self.ctx.team_b.manager}")
            lines.append("")

        tactical_categories = {
            InsightCategory.PRESSING,
            InsightCategory.FORMATION,
            InsightCategory.FLANK_PLAY,
            InsightCategory.DEFENDING,
            InsightCategory.ATTACKING,
        }

        relevant = [
            i for i in self.insights
            if i.category in tactical_categories
        ]

        if relevant:
            lines.append("  📋 Key tactical observations:\n")
            for insight in relevant[:5]:
                icon = {
                    InsightPriority.CRITICAL: "🔴",
                    InsightPriority.HIGH: "🟠",
                    InsightPriority.MEDIUM: "🟡",
                    InsightPriority.LOW: "🟢",
                }.get(insight.priority, "•")
                lines.append(f"  {icon} {insight.title}")
                lines.append(f"    {insight.description}")
                if insight.recommendation:
                    lines.append(f"    💡 {insight.recommendation}")
                lines.append("")
        else:
            lines.append("  Tactical analysis is still building up — not enough data yet.")

        return CopilotResponse(
            text="\n".join(lines),
            data={"tactical_insights": len(relevant)},
            suggestions=[
                "Show me the starting lineups",
                "How's the possession split?",
                f"How is Vinícius Jr. performing?",
            ],
        )

    def _handle_events(self, query: str) -> CopilotResponse:
        """Handle event-related queries."""
        if not self.match_state:
            return self._no_data_response()

        counts = self.match_state.stats.event_counts
        epm = self.match_state.stats.events_per_minute
        total = sum(counts.values())

        lines = [
            f"📋 **Match Events — {self._team_a} vs {self._team_b}**\n",
            f"  Total actions detected: {total}",
            f"  Intensity: {epm:.1f} events per minute",
        ]

        if epm > 5:
            lines.append("  🔥 This is a HIGH-TEMPO match!\n")
        elif epm > 3:
            lines.append("  ⚡ Good pace to this game.\n")
        else:
            lines.append("  🐢 Pretty slow-paced affair so far.\n")

        event_names = {
            "pass": "Passes",
            "shot": "Shots",
            "possession_change": "Turnovers",
            "ball_out": "Ball out of play",
            "interception": "Interceptions",
        }
        event_icons = {
            "pass": "🔄", "shot": "⚽", "possession_change": "🔀",
            "ball_out": "↗️", "interception": "🛡️",
        }

        lines.append("  Event breakdown:")
        for event_type, count in sorted(counts.items(), key=lambda x: -x[1]):
            icon = event_icons.get(event_type, "•")
            name = event_names.get(event_type, event_type)
            bar = "█" * min(count * 2, 25)
            lines.append(f"    {icon} {name:<20s} : {count:>3d}  {bar}")

        return CopilotResponse(
            text="\n".join(lines),
            data={"event_counts": counts, "events_per_minute": epm},
            suggestions=[
                "Who scored the goals?",
                "What's the tactical picture?",
                "Give me a full match summary",
            ],
        )

    def _handle_stats(self, query: str) -> CopilotResponse:
        """Handle stats-related queries — fan-friendly language."""
        if not self.match_state:
            return self._no_data_response()

        stats = self.match_state.stats
        duration = stats.total_frames / 30  # approximate seconds

        lines = [
            f"📊 **Match Statistics — {self._team_a} vs {self._team_b}**\n",
            f"  ⏱️  Match duration analyzed : {duration:.0f} seconds",
            f"  👥 Average players on screen: {stats.avg_players_per_frame:.0f}",
            f"  ⚽ Ball tracked             : {stats.ball_detection_rate:.0%} of the time",
        ]

        # Territory in fan-friendly language
        left_terr = stats.ball_territory_left_pct
        right_terr = stats.ball_territory_right_pct
        lines.extend([
            f"\n  🗺️ Territory:",
            f"    {self._team_a}: {left_terr:.0f}%",
            f"    {self._team_b}: {right_terr:.0f}%",
        ])

        # Events
        total_events = sum(stats.event_counts.values())
        lines.extend([
            f"\n  📋 Match Activity:",
            f"    Total events : {total_events}",
            f"    Events/min   : {stats.events_per_minute:.1f}",
        ])

        for etype, count in sorted(stats.event_counts.items()):
            lines.append(f"    {etype.replace('_', ' ').title():<20s} : {count}")

        return CopilotResponse(
            text="\n".join(lines),
            data=stats.to_dict(),
            suggestions=[
                "Who's been the best player?",
                "Tell me about the formations",
                "What's the prediction?",
            ],
        )

    def _handle_insights(self, query: str) -> CopilotResponse:
        """Handle insight-related queries."""
        if not self.insights:
            return CopilotResponse(
                text="💡 Not enough data for tactical insights yet. Let the match develop!",
                suggestions=["Show me the stats", "How's the possession?"],
            )

        lines = [f"💡 **Tactical Analysis — {self._team_a} vs {self._team_b}**\n"]

        priority_icons = {
            InsightPriority.CRITICAL: "🚨",
            InsightPriority.HIGH: "🔥",
            InsightPriority.MEDIUM: "📌",
            InsightPriority.LOW: "💬",
            InsightPriority.INFO: "ℹ️",
        }

        for i, insight in enumerate(self.insights[:8], 1):
            icon = priority_icons.get(insight.priority, "•")
            lines.append(f"  {i}. {icon} **{insight.title}**")
            lines.append(f"     {insight.description}")
            if insight.recommendation:
                lines.append(f"     💡 {insight.recommendation}")
            lines.append("")

        if len(self.insights) > 8:
            lines.append(f"  ... plus {len(self.insights) - 8} more observations")

        return CopilotResponse(
            text="\n".join(lines),
            data={"total_insights": len(self.insights)},
            suggestions=[
                "What's the score?",
                f"How is Enzo Fernández doing?",
                "Show me the zone map",
            ],
        )

    def _handle_zones(self, query: str) -> CopilotResponse:
        """Handle zone/area queries in fan-friendly language."""
        if not self.match_state:
            return self._no_data_response()

        zones = self.match_state.stats.zone_occupancy
        if not zones:
            return CopilotResponse(
                text="🗺️ Zone data not available yet.",
                suggestions=["Show me the stats"],
            )

        lines = [
            f"🗺️ **Pitch Map — Where the action is happening**\n",
            f"  {self._team_a} vs {self._team_b}\n",
            "  Player presence across the pitch:\n",
        ]

        zone_friendly_names = {
            "def_left": "Left of Defense",
            "def_center": "Central Defense",
            "def_right": "Right of Defense",
            "mid_left": "Left Midfield",
            "mid_center": "Central Midfield",
            "mid_right": "Right Midfield",
            "atk_left": "Left Wing Attack",
            "atk_center": "Central Attack",
            "atk_right": "Right Wing Attack",
        }

        zone_names = [
            ["def_left", "def_center", "def_right"],
            ["mid_left", "mid_center", "mid_right"],
            ["atk_left", "atk_center", "atk_right"],
        ]
        row_labels = ["DEFENSE  ", "MIDFIELD ", "ATTACK   "]

        for row, label in zip(zone_names, row_labels):
            row_str = f"  {label} │"
            for zone in row:
                pct = zones.get(zone, 0)
                bar = "█" * int(pct / 5) if pct > 0 else "·"
                row_str += f" {pct:>3.0f}% {bar:<6s}│"
            lines.append(row_str)

        lines.append("")

        # Flank analysis in natural language
        left_total = sum(v for k, v in zones.items() if "left" in k)
        right_total = sum(v for k, v in zones.items() if "right" in k)
        center_total = sum(v for k, v in zones.items() if "center" in k)

        if left_total > right_total + 10:
            lines.append("  📍 Heavy focus on the LEFT FLANK — lots of wing play!")
        elif right_total > left_total + 10:
            lines.append("  📍 The action is concentrated on the RIGHT SIDE.")
        else:
            lines.append("  ⚖️ Balanced across both flanks.")

        if center_total > 40:
            lines.append("  📍 Central areas are congested — packed midfield!")

        return CopilotResponse(
            text="\n".join(lines),
            data={"zone_occupancy": zones},
            suggestions=[
                "What tactics are they using?",
                "Show the starting lineups",
                "Who's winning the midfield battle?",
            ],
        )

    def _handle_player(self, query: str) -> CopilotResponse:
        """Handle player-specific queries."""
        if not self.ctx:
            return CopilotResponse(
                text="⚠️ No player data available. Match context not loaded.",
                suggestions=["Show me the stats", "What's happening tactically?"],
            )

        from utils.match_context import find_player

        result = find_player(self.ctx, query)

        if not result:
            # Try to find any name-like word in the query
            words = query.split()
            for word in words:
                if len(word) > 3:
                    result = find_player(self.ctx, word)
                    if result:
                        break

        if not result:
            lines = [
                "🤔 I couldn't find that player. Here are the players in this match:\n",
            ]
            for team in [self.ctx.team_a, self.ctx.team_b]:
                if team:
                    lines.append(f"  {team.display_name}:")
                    for p in team.players:
                        lines.append(f"    #{p.number} {p.name} ({p.position})")
                    lines.append("")
            return CopilotResponse(
                text="\n".join(lines),
                suggestions=["How is Messi playing?", "Show me Vinícius Jr's stats", "Who's MOTM?"],
            )

        player, team = result

        lines = [
            f"👤 **{player.name}** — {team.display_name}\n",
            f"  🏷️ #{player.number} | {player.position} | Club: {player.club}",
            f"  ⏱️ Minutes played: {player.minutes_played}'\n",
            f"  ⚽ Goals & Chances:",
            f"     Goals: {player.goals}  |  Assists: {player.assists}",
            f"     Shots: {player.shots} ({player.shots_on_target} on target)",
        ]

        if player.shots > 0:
            lines.append(f"     Shot accuracy: {player.shot_accuracy:.0f}%")

        lines.extend([
            f"\n  🔄 Passing:",
            f"     Completed: {player.passes_completed}/{player.passes_attempted}",
            f"     Accuracy: {player.pass_accuracy:.0f}%",
            f"\n  🛡️ Defensive work:",
            f"     Tackles: {player.tackles}  |  Interceptions: {player.interceptions}",
            f"\n  🏃 Physical:",
            f"     Distance: {player.distance_covered_km:.1f} km",
            f"     Sprints: {player.sprints}  |  Touches: {player.touches}",
            f"\n  ⭐ Match Rating: {player.rating:.1f}/10",
        ])

        if player.rating >= 8.0:
            lines.append(f"     🌟 Outstanding performance!")
        elif player.rating >= 7.5:
            lines.append(f"     👏 Solid display!")
        elif player.rating < 6.5:
            lines.append(f"     😐 A quiet game so far.")

        return CopilotResponse(
            text="\n".join(lines),
            data={"player_name": player.name, "rating": player.rating},
            suggestions=[
                "Who's man of the match?",
                "Show me the starting lineups",
                f"How about {self.ctx.team_b.players[0].name}?" if self.ctx.team_b and team == self.ctx.team_a else f"How about {self.ctx.team_a.players[0].name}?",
            ],
        )

    def _handle_team(self, query: str) -> CopilotResponse:
        """Handle team-related queries."""
        if not self.ctx:
            return self._no_data_response()

        # Figure out which team
        query_lower = query.lower()
        team = None
        if self.ctx.team_a and self.ctx.team_a.name.lower() in query_lower:
            team = self.ctx.team_a
        elif self.ctx.team_b and self.ctx.team_b.name.lower() in query_lower:
            team = self.ctx.team_b
        else:
            # Show both teams
            lines = [f"🏟️ **{self.ctx.title}**\n"]
            for t in [self.ctx.team_a, self.ctx.team_b]:
                if t:
                    total_goals = sum(p.goals for p in t.players)
                    avg_rating = sum(p.rating for p in t.players) / max(len(t.players), 1)
                    lines.extend([
                        f"  {t.display_name}",
                        f"    Formation: {t.formation} | Manager: {t.manager}",
                        f"    Goals: {total_goals} | Avg Rating: {avg_rating:.1f}",
                        "",
                    ])
            return CopilotResponse(
                text="\n".join(lines),
                suggestions=[f"Tell me about {self.ctx.team_a.name}", f"Tell me about {self.ctx.team_b.name}"],
            )

        total_goals = sum(p.goals for p in team.players)
        total_shots = sum(p.shots for p in team.players)
        total_passes = sum(p.passes_completed for p in team.players)
        avg_rating = sum(p.rating for p in team.players) / max(len(team.players), 1)
        best = max(team.players, key=lambda p: p.rating) if team.players else None
        top_scorer = max(team.players, key=lambda p: p.goals) if team.players else None

        lines = [
            f"{team.flag} **{team.name}** — Team Report\n",
            f"  🧑‍💼 Manager: {team.manager}",
            f"  📋 Formation: {team.formation}",
            f"  👕 Jersey: {team.jersey_color}\n",
            f"  📊 Team Stats:",
            f"    Goals: {total_goals}  |  Shots: {total_shots}",
            f"    Passes completed: {total_passes}",
            f"    Average rating: {avg_rating:.1f}\n",
        ]

        if best:
            lines.append(f"  ⭐ Best performer: {best.name} ({best.rating:.1f})")
        if top_scorer and top_scorer.goals > 0:
            lines.append(f"  ⚽ Top scorer: {top_scorer.name} ({top_scorer.goals} goals)")

        lines.append(f"\n  Squad ({len(team.players)} players):")
        for p in sorted(team.players, key=lambda x: x.number):
            lines.append(p.summary_line())

        return CopilotResponse(
            text="\n".join(lines),
            data={"team": team.name},
            suggestions=[
                f"How is {best.name} playing?" if best else "Show me the lineup",
                "What's the score?",
                "Show me the tactical breakdown",
            ],
        )

    def _handle_lineup(self, query: str) -> CopilotResponse:
        """Handle lineup requests."""
        if not self.ctx:
            return self._no_data_response()

        lines = [f"📋 **Starting Lineups — {self.ctx.title}**\n"]

        for team in [self.ctx.team_a, self.ctx.team_b]:
            if not team:
                continue
            lines.append(f"  {team.display_name} ({team.formation})")
            lines.append(f"  Manager: {team.manager}\n")

            # Group by position type
            pos_order = {"GK": 1, "RB": 2, "CB": 3, "LB": 4, "CDM": 5, "CM": 6, "CAM": 7, "RW": 8, "LW": 9, "ST": 10, "CF": 11}
            sorted_players = sorted(team.players, key=lambda p: pos_order.get(p.position, 99))

            for p in sorted_players:
                star = "⭐" if p.rating >= 8.0 else "  "
                lines.append(f"  {star} #{p.number:>2d}  {p.name:<22s}  {p.position:>3s}  ({p.club})")

            lines.append("")

        return CopilotResponse(
            text="\n".join(lines),
            suggestions=[
                "How is Messi performing?",
                "What's the score?",
                "What formation are they playing?",
            ],
        )

    def _handle_scoreline(self, query: str) -> CopilotResponse:
        """Handle score queries."""
        if not self.ctx:
            return self._no_data_response()

        from utils.match_context import get_scorers

        scorers = get_scorers(self.ctx)
        team_a_goals = sum(p.goals for p in (self.ctx.team_a.players if self.ctx.team_a else []))
        team_b_goals = sum(p.goals for p in (self.ctx.team_b.players if self.ctx.team_b else []))

        lines = [
            f"⚽ **SCORELINE**\n",
            f"  {self._team_a}  {team_a_goals} - {team_b_goals}  {self._team_b}\n",
        ]

        if team_a_goals == team_b_goals:
            lines.append("  ⚖️ It's all square!")
        elif team_a_goals > team_b_goals:
            lines.append(f"  🔥 {self._team_a} in the lead!")
        else:
            lines.append(f"  🔥 {self._team_b} in the lead!")

        if scorers:
            lines.append("\n  ⚽ Goal scorers:")
            for player, team in scorers:
                for _ in range(player.goals):
                    lines.append(f"    ⚽ {player.name} ({team.flag} {team.short})")

        if not scorers:
            lines.append("\n  No goals yet — both defenses holding firm! 🛡️")

        return CopilotResponse(
            text="\n".join(lines),
            suggestions=[
                "Who's been the best player?",
                "How many shots have there been?",
                "What's the prediction?",
            ],
        )

    def _handle_motm(self, query: str) -> CopilotResponse:
        """Handle Man of the Match queries."""
        if not self.ctx:
            return self._no_data_response()

        from utils.match_context import get_motm

        result = get_motm(self.ctx)
        if not result:
            return CopilotResponse(text="🏆 Can't determine MOTM yet — not enough data.")

        player, team = result

        lines = [
            f"🏆 **Man of the Match**\n",
            f"  ⭐ {player.name} ({team.display_name})\n",
            f"  Position: {player.position} | #{player.number}",
            f"  Club: {player.club}\n",
            f"  Match Rating: {player.rating:.1f}/10 🌟\n",
            f"  Key stats:",
            f"    ⚽ Goals: {player.goals}  |  🅰️ Assists: {player.assists}",
            f"    🔄 Passes: {player.passes_completed}/{player.passes_attempted} ({player.pass_accuracy:.0f}%)",
            f"    🛡️ Tackles: {player.tackles}  |  Interceptions: {player.interceptions}",
            f"    🏃 Distance: {player.distance_covered_km:.1f} km  |  Sprints: {player.sprints}",
        ]

        if player.goals > 0:
            lines.append(f"\n  🎯 Match-winning contribution with {player.goals} goal(s)!")
        elif player.assists > 0:
            lines.append(f"\n  🎯 Creative masterclass with {player.assists} assist(s)!")
        else:
            lines.append(f"\n  🎯 Dominated the game with work rate and quality!")

        return CopilotResponse(
            text="\n".join(lines),
            data={"motm": player.name, "rating": player.rating},
            suggestions=[
                f"Tell me more about {player.name}",
                "What's the final score?",
                "Give me a full summary",
            ],
        )

    def _handle_summary(self, query: str) -> CopilotResponse:
        """Handle full summary requests — like a pundit's match report."""
        lines = [
            "═" * 52,
            f"  📋 MATCH REPORT",
            "═" * 52, "",
        ]

        if self.ctx:
            lines.extend([
                f"  🏟️ {self.ctx.tournament}",
                f"     {self.ctx.stage}",
                f"     {self.ctx.venue}",
                f"     {self.ctx.title}\n",
            ])

            # Scoreline
            team_a_goals = sum(p.goals for p in (self.ctx.team_a.players if self.ctx.team_a else []))
            team_b_goals = sum(p.goals for p in (self.ctx.team_b.players if self.ctx.team_b else []))
            lines.append(f"  ⚽ Score: {self._team_a} {team_a_goals} - {team_b_goals} {self._team_b}\n")

        # Stats
        if self.match_state:
            stats = self.match_state.stats
            lines.extend([
                "  📊 Key Numbers:",
                f"    Territory: {stats.ball_territory_left_pct:.0f}%-{stats.ball_territory_right_pct:.0f}%",
                f"    Events: {sum(stats.event_counts.values())} ({stats.events_per_minute:.1f}/min)",
                "",
            ])

        # Top insights
        if self.insights:
            lines.append("  💡 Tactical Takeaways:")
            for insight in self.insights[:3]:
                lines.append(f"    • {insight.title}: {insight.description[:80]}")
            lines.append("")

        # Prediction
        if self.prediction:
            p = self.prediction
            lines.extend([
                "  🔮 Predicted Outcome:",
                f"    {p.predicted_outcome.upper()} "
                f"(Win: {p.win_probability:.0%} | "
                f"Draw: {p.draw_probability:.0%} | "
                f"Loss: {p.loss_probability:.0%})",
                "",
            ])

        # MOTM
        if self.ctx:
            from utils.match_context import get_motm
            motm_result = get_motm(self.ctx)
            if motm_result:
                player, team = motm_result
                lines.append(f"  🏆 Man of the Match: {player.name} ({team.short}) — {player.rating:.1f}/10")

        lines.extend(["", "═" * 52])

        return CopilotResponse(
            text="\n".join(lines),
            suggestions=[
                "Show me the full lineups",
                "Tell me about the best player",
                "Show zone occupancy",
            ],
        )

    def _handle_help(self, query: str) -> CopilotResponse:
        """Handle help requests."""
        lines = [
            "🤖 **AI Tactical Analyst — Your Match Copilot**\n",
            "  I can tell you everything about this match! Try asking:\n",
            "  ⚽ The Basics:",
            '     "What\'s the score?"',
            '     "Show me the lineups"\n',
            "  👤 Player Deep-Dives:",
            '     "How is Messi playing?"',
            '     "Show me Vinícius Jr\'s stats"',
            '     "Who\'s man of the match?"\n',
            "  🔮 Predictions & Insights:",
            '     "Who\'s going to win?"',
            '     "What do you think is happening tactically?"',
            '     "What formation are they using?"\n',
            "  📊 Stats & Analysis:",
            '     "Show me the match stats"',
            '     "How\'s the possession split?"',
            '     "Show me the pitch zones"\n',
            "  🏟️ Teams:",
            '     "Tell me about Brazil"',
            '     "Tell me about Argentina"\n',
            "  📋 Summary:",
            '     "Give me a full match report"',
            '     "Recap the match"\n',
            "  Just type naturally — I understand football! ⚽",
        ]

        return CopilotResponse(
            text="\n".join(lines),
        )

    def _handle_unknown(self, query: str) -> CopilotResponse:
        """Handle unrecognized queries."""
        return CopilotResponse(
            text=(
                "🤔 Hmm, I didn't quite catch that! As your match analyst, I can help with:\n\n"
                "  ⚽ Score & events\n"
                "  👤 Player stats (e.g. 'How is Messi playing?')\n"
                "  🎯 Tactical analysis\n"
                "  🔮 Match predictions\n"
                "  📋 Lineups & formations\n"
                "  🏟️ Team info (Brazil, Argentina)\n\n"
                "  Try asking something like:\n"
                '  → "What\'s the score?"\n'
                '  → "Who\'s the best player?"\n'
                '  → "Give me a match summary"'
            ),
            suggestions=["What's the score?", "Who's man of the match?", "Tell me about the tactics"],
        )

    def _no_data_response(self) -> CopilotResponse:
        """Response when no match data is loaded."""
        return CopilotResponse(
            text=(
                "⚠️ I'm still waiting for the match data to load!\n"
                "  Hit the ▶ Analyze button to process a video first."
            ),
        )

    # ── LLM Integration ───────────────────────────────────────

    def build_llm_prompt(self, user_query: str) -> str:
        """Build a complete prompt for LLM-based response generation."""
        context_parts = [
            "You are a friendly, knowledgeable football analyst covering the 2026 FIFA World Cup.",
            "You speak like a TV pundit — passionate, insightful, and accessible to fans.",
            "Answer the user's question using the match data below.\n",
        ]

        if self.ctx:
            context_parts.append(f"Match: {self.ctx.title}")
            context_parts.append(f"Tournament: {self.ctx.tournament}")
            context_parts.append(f"Stage: {self.ctx.stage}")

        if self.match_state:
            stats = self.match_state.stats
            context_parts.extend([
                f"\n=== MATCH DATA ===",
                f"Territory: {stats.ball_territory_left_pct:.0f}% - {stats.ball_territory_right_pct:.0f}%",
                f"Events: {stats.event_counts}",
                f"Events/minute: {stats.events_per_minute:.1f}",
            ])

        if self.insights:
            context_parts.append("\n=== KEY INSIGHTS ===")
            for insight in self.insights[:5]:
                context_parts.append(f"- {insight.title}: {insight.description[:100]}")

        if self.prediction:
            p = self.prediction
            context_parts.extend([
                "\n=== PREDICTION ===",
                f"Win: {p.win_probability:.1%}, Draw: {p.draw_probability:.1%}, Loss: {p.loss_probability:.1%}",
            ])

        context_parts.extend([
            f"\n=== USER QUESTION ===",
            user_query,
            "\n=== YOUR RESPONSE (be enthusiastic, use football terms, mention players by name) ===",
        ])

        return "\n".join(context_parts)

    # ── CLI Chat Interface ─────────────────────────────────────

    def run_cli(self) -> None:
        """Launch the interactive CLI chat interface."""
        title = self.ctx.title if self.ctx else "Match Analysis"
        print("\n" + "═" * 60)
        print(f"  🤖 AI TACTICAL ANALYST — COPILOT")
        print(f"  ⚽ {title}")
        print("═" * 60)
        print('  Type your questions about the match.')
        print('  Type "help" for available commands.')
        print('  Type "quit" to exit.\n')

        while True:
            try:
                user_input = input("  You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  👋 Goodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q", "bye"):
                print("  👋 See you at the next match!")
                break

            response = self.query(user_input)

            print()
            for line in response.text.split("\n"):
                print(f"  {line}")
            print()

            if response.suggestions:
                print("  💬 You might also ask:")
                for s in response.suggestions[:3]:
                    print(f"     • {s}")
                print()

    def get_status(self) -> Dict[str, str]:
        """Get current agent status."""
        return {
            "agent": "CopilotAgent",
            "status": "ready",
            "match_data": "loaded" if self.match_state else "none",
            "insights": str(len(self.insights)),
            "prediction": "loaded" if self.prediction else "none",
            "history_length": str(len(self.conversation_history)),
            "match_context": self.ctx.title if self.ctx else "none",
        }
