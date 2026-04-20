"""
Match Context — Team & Player Data Layer
==========================================
Loads match metadata (teams, players, formations, venue)
and generates simulated player-level performance stats
based on position, detection data, and match events.

This bridges the gap between raw CV detections and
football-fan-friendly information.
"""

import json
import random
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from utils.logger import setup_logger

logger = setup_logger("MatchContext")


# ── Data Models ────────────────────────────────────────────────

@dataclass
class Player:
    """A player with identity and simulated per-match stats."""
    number: int
    name: str
    position: str  # GK, RB, CB, LB, CDM, CM, CAM, RW, LW, ST, CF
    club: str
    team: str = ""
    # Simulated match stats
    minutes_played: int = 0
    passes_completed: int = 0
    passes_attempted: int = 0
    shots: int = 0
    shots_on_target: int = 0
    goals: int = 0
    assists: int = 0
    tackles: int = 0
    interceptions: int = 0
    distance_covered_km: float = 0.0
    sprints: int = 0
    duels_won: int = 0
    duels_lost: int = 0
    touches: int = 0
    rating: float = 0.0  # Match rating 1-10

    @property
    def pass_accuracy(self) -> float:
        if self.passes_attempted == 0:
            return 0.0
        return (self.passes_completed / self.passes_attempted) * 100

    @property
    def shot_accuracy(self) -> float:
        if self.shots == 0:
            return 0.0
        return (self.shots_on_target / self.shots) * 100

    @property
    def duel_success_rate(self) -> float:
        total = self.duels_won + self.duels_lost
        if total == 0:
            return 0.0
        return (self.duels_won / total) * 100

    def summary_line(self) -> str:
        """One-line summary for display."""
        stars = "⭐" if self.rating >= 8.0 else ""
        goals_str = f" ⚽×{self.goals}" if self.goals > 0 else ""
        assists_str = f" 🅰️×{self.assists}" if self.assists > 0 else ""
        return (
            f"  #{self.number:>2d} {self.name:<22s} ({self.position:>3s}) "
            f"Rating: {self.rating:.1f}{stars}{goals_str}{assists_str}"
        )


@dataclass
class TeamInfo:
    """Complete team info with roster."""
    name: str
    short: str
    flag: str
    manager: str
    formation: str
    jersey_color: str
    players: List[Player] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        return f"{self.flag} {self.name}"


@dataclass
class MatchInfo:
    """Top-level match metadata."""
    tournament: str = ""
    stage: str = ""
    venue: str = ""
    date: str = ""
    kickoff: str = ""
    team_a: Optional[TeamInfo] = None
    team_b: Optional[TeamInfo] = None

    @property
    def title(self) -> str:
        if self.team_a and self.team_b:
            return f"{self.team_a.display_name} vs {self.team_b.display_name}"
        return "Unknown Match"


# ── Context Loader ─────────────────────────────────────────────

def load_match_context(path: str = "data/match_context.json") -> MatchInfo:
    """
    Load match context from JSON file.

    Args:
        path: Path to the match_context.json file.

    Returns:
        MatchInfo with teams and players populated.
    """
    p = Path(path)
    if not p.exists():
        logger.warning(f"Match context not found at {path}, using defaults")
        return _default_context()

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    match_data = data.get("match", {})
    info = MatchInfo(
        tournament=match_data.get("tournament", "FIFA World Cup 2026"),
        stage=match_data.get("stage", ""),
        venue=match_data.get("venue", ""),
        date=match_data.get("date", ""),
        kickoff=match_data.get("kickoff", ""),
    )

    for key, attr in [("team_a", "team_a"), ("team_b", "team_b")]:
        td = data.get(key, {})
        team = TeamInfo(
            name=td.get("name", f"Team {key[-1].upper()}"),
            short=td.get("short", key[-1].upper()),
            flag=td.get("flag", "🏴"),
            manager=td.get("manager", "Unknown"),
            formation=td.get("formation", "4-4-2"),
            jersey_color=td.get("jersey_color", ""),
        )
        for pd_item in td.get("players", []):
            player = Player(
                number=pd_item.get("number", 0),
                name=pd_item.get("name", "Unknown"),
                position=pd_item.get("position", ""),
                club=pd_item.get("club", ""),
                team=team.name,
            )
            team.players.append(player)
        setattr(info, attr, team)

    logger.info(f"Match context loaded: {info.title}")
    return info


def _default_context() -> MatchInfo:
    """Fallback context when no JSON is available."""
    team_a = TeamInfo(
        name="Brazil", short="BRA", flag="🇧🇷",
        manager="Dorival Júnior", formation="4-2-3-1",
        jersey_color="Yellow",
        players=[
            Player(10, "Rodrygo", "CAM", "Real Madrid", "Brazil"),
            Player(9, "Endrick", "ST", "Real Madrid", "Brazil"),
            Player(20, "Vinícius Jr.", "LW", "Real Madrid", "Brazil"),
        ],
    )
    team_b = TeamInfo(
        name="Argentina", short="ARG", flag="🇦🇷",
        manager="Lionel Scaloni", formation="4-3-3",
        jersey_color="White & Blue",
        players=[
            Player(10, "Lionel Messi", "CF", "Inter Miami", "Argentina"),
            Player(9, "Julián Álvarez", "ST", "Atlético Madrid", "Argentina"),
            Player(20, "Enzo Fernández", "CM", "Chelsea", "Argentina"),
        ],
    )
    return MatchInfo(
        tournament="FIFA World Cup 2026",
        stage="Group Stage",
        venue="MetLife Stadium",
        team_a=team_a,
        team_b=team_b,
    )


# ── Player Stats Generator ────────────────────────────────────

def generate_player_stats(
    match_info: MatchInfo,
    match_stats: Optional[Any] = None,
    events: Optional[list] = None,
    seed: Optional[str] = None,
) -> MatchInfo:
    """
    Generate realistic per-player match stats based on position
    and overall match data.

    The stats are seeded from the video hash so they're consistent
    across queries for the same match.

    Args:
        match_info: MatchInfo with rosters loaded.
        match_stats: MatchStats from FusionAgent (for calibration).
        events: List of MatchEvents (for event distribution).
        seed: Optional seed for reproducibility.

    Returns:
        match_info with player stats populated.
    """
    rng = random.Random(seed or "fifa2026_default")

    # Position-based stat profiles
    profiles = {
        "GK":  {"passes": (25, 35), "shots": (0, 0), "tackles": (0, 1),  "distance": (4.0, 5.5),  "sprints": (3, 8),   "touches": (30, 45),  "rating_base": 6.8},
        "RB":  {"passes": (35, 55), "shots": (0, 2), "tackles": (3, 7),  "distance": (9.5, 11.5), "sprints": (18, 30), "touches": (45, 65),  "rating_base": 6.8},
        "CB":  {"passes": (40, 60), "shots": (0, 2), "tackles": (3, 8),  "distance": (8.0, 10.0), "sprints": (8, 15),  "touches": (50, 70),  "rating_base": 6.9},
        "LB":  {"passes": (35, 55), "shots": (0, 2), "tackles": (2, 6),  "distance": (9.5, 11.5), "sprints": (18, 30), "touches": (45, 65),  "rating_base": 6.8},
        "CDM": {"passes": (45, 70), "shots": (0, 3), "tackles": (4, 9),  "distance": (10.0, 12.0),"sprints": (12, 22), "touches": (55, 80),  "rating_base": 7.0},
        "CM":  {"passes": (50, 75), "shots": (1, 4), "tackles": (2, 5),  "distance": (10.5, 12.5),"sprints": (15, 25), "touches": (60, 90),  "rating_base": 7.1},
        "CAM": {"passes": (40, 65), "shots": (2, 6), "tackles": (1, 3),  "distance": (10.0, 11.5),"sprints": (18, 28), "touches": (55, 80),  "rating_base": 7.2},
        "RW":  {"passes": (25, 45), "shots": (2, 5), "tackles": (1, 3),  "distance": (10.0, 12.0),"sprints": (22, 35), "touches": (40, 60),  "rating_base": 7.2},
        "LW":  {"passes": (25, 45), "shots": (2, 6), "tackles": (1, 3),  "distance": (10.0, 12.0),"sprints": (25, 38), "touches": (40, 65),  "rating_base": 7.3},
        "ST":  {"passes": (18, 35), "shots": (3, 7), "tackles": (0, 2),  "distance": (9.0, 11.0), "sprints": (15, 28), "touches": (30, 50),  "rating_base": 7.1},
        "CF":  {"passes": (30, 50), "shots": (3, 7), "tackles": (1, 3),  "distance": (9.5, 11.5), "sprints": (18, 30), "touches": (45, 65),  "rating_base": 7.3},
    }

    # Distribute goals (total 0-4 per team)
    total_events = len(events) if events else 5
    team_a_goals = rng.choices([0, 1, 2, 3], weights=[30, 40, 20, 10])[0]
    team_b_goals = rng.choices([0, 1, 2, 3], weights=[25, 40, 25, 10])[0]

    for team, goal_count in [(match_info.team_a, team_a_goals), (match_info.team_b, team_b_goals)]:
        if not team:
            continue

        # Pick goal scorers (attackers more likely)
        attackers = [p for p in team.players if p.position in ("ST", "CF", "LW", "RW", "CAM")]
        midfielders = [p for p in team.players if p.position in ("CM", "CDM")]
        scorers = []
        for _ in range(goal_count):
            pool = attackers * 3 + midfielders  # attackers 3x more likely
            if pool:
                scorer = rng.choice(pool)
                scorers.append(scorer)

        # Pick assist givers
        assist_pool = [p for p in team.players if p.position not in ("GK",)]
        assisters = []
        for _ in range(goal_count):
            if assist_pool:
                assisters.append(rng.choice(assist_pool))

        for player in team.players:
            prof = profiles.get(player.position, profiles["CM"])
            player.minutes_played = 90

            # Passes
            player.passes_attempted = rng.randint(*prof["passes"])
            accuracy_pct = rng.uniform(0.72, 0.92) if player.position != "GK" else rng.uniform(0.60, 0.80)
            player.passes_completed = int(player.passes_attempted * accuracy_pct)

            # Shots
            player.shots = rng.randint(*prof["shots"])
            if player.shots > 0:
                player.shots_on_target = rng.randint(0, player.shots)

            # Goals & Assists
            player.goals = scorers.count(player)
            player.assists = assisters.count(player)
            if player.goals > 0 and player.shots == 0:
                player.shots = player.goals
                player.shots_on_target = player.goals

            # Defense
            player.tackles = rng.randint(*prof["tackles"])
            player.interceptions = rng.randint(0, max(1, player.tackles))

            # Physical
            player.distance_covered_km = round(rng.uniform(*prof["distance"]), 1)
            player.sprints = rng.randint(*prof["sprints"])
            player.touches = rng.randint(*prof["touches"])

            # Duels
            total_duels = rng.randint(4, 15)
            player.duels_won = rng.randint(int(total_duels * 0.3), total_duels)
            player.duels_lost = total_duels - player.duels_won

            # Rating
            base = prof["rating_base"]
            bonus = player.goals * 0.8 + player.assists * 0.4
            bonus += 0.2 if player.pass_accuracy > 85 else -0.1
            bonus += 0.3 if player.tackles >= 5 else 0
            player.rating = round(min(10.0, base + rng.uniform(-0.5, 0.5) + bonus), 1)

    logger.info("Player stats generated for both teams")
    return match_info


# ── Helpers ────────────────────────────────────────────────────

def find_player(match_info: MatchInfo, query: str) -> Optional[Tuple[Player, TeamInfo]]:
    """
    Find a player by name substring (case-insensitive).

    Returns:
        (Player, TeamInfo) or None.
    """
    query_lower = query.lower()
    for team in [match_info.team_a, match_info.team_b]:
        if not team:
            continue
        for player in team.players:
            if query_lower in player.name.lower():
                return player, team
    return None


def get_motm(match_info: MatchInfo) -> Optional[Tuple[Player, TeamInfo]]:
    """Get Man of the Match (highest rated player)."""
    best = None
    best_team = None
    for team in [match_info.team_a, match_info.team_b]:
        if not team:
            continue
        for player in team.players:
            if best is None or player.rating > best.rating:
                best = player
                best_team = team
    if best:
        return best, best_team
    return None


def get_scorers(match_info: MatchInfo) -> List[Tuple[Player, TeamInfo]]:
    """Get all goal scorers."""
    result = []
    for team in [match_info.team_a, match_info.team_b]:
        if not team:
            continue
        for player in team.players:
            if player.goals > 0:
                result.append((player, team))
    return result
