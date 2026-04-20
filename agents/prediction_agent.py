"""
Prediction Agent
=================
Agent 5 of the Multi-Agent System.

Responsible for:
- Extracting ML features from MatchState
- Training a match outcome classifier
- Predicting win / draw / loss probabilities
- Providing confidence-calibrated predictions

Input:  MatchState (from FusionAgent)
Output: MatchPrediction — win/draw/loss probabilities

Architecture:
    MatchState → Feature Engineering → ML Model → Probabilities

Models supported:
- Logistic Regression (default, fast, interpretable)
- Random Forest (higher accuracy, less interpretable)

The agent ships with a synthetic training dataset so it works
out of the box. Replace with real match data for production use.
"""

import json
import time
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR, MODELS_DIR
from utils.logger import setup_logger
from agents.fusion_agent import MatchState, MatchStats

logger = setup_logger("PredictionAgent")


# ── Prediction Output ─────────────────────────────────────────

@dataclass
class MatchPrediction:
    """
    Prediction output from the Prediction Agent.

    Attributes:
        win_probability: Probability of Team A winning.
        draw_probability: Probability of a draw.
        loss_probability: Probability of Team A losing.
        predicted_outcome: Most likely outcome label.
        confidence: Confidence in the prediction [0.0, 1.0].
        features_used: Feature names + values used for prediction.
        model_name: Name of the ML model used.
    """

    win_probability: float = 0.0
    draw_probability: float = 0.0
    loss_probability: float = 0.0
    predicted_outcome: str = "unknown"
    confidence: float = 0.0
    features_used: Dict[str, float] = field(default_factory=dict)
    model_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "win_probability": round(self.win_probability, 4),
            "draw_probability": round(self.draw_probability, 4),
            "loss_probability": round(self.loss_probability, 4),
            "predicted_outcome": self.predicted_outcome,
            "confidence": round(self.confidence, 4),
            "model_name": self.model_name,
            "features_used": {
                k: round(v, 4) for k, v in self.features_used.items()
            },
        }

    def __str__(self) -> str:
        return (
            f"Prediction ({self.model_name}):\n"
            f"  Win  : {self.win_probability:.1%}\n"
            f"  Draw : {self.draw_probability:.1%}\n"
            f"  Loss : {self.loss_probability:.1%}\n"
            f"  → {self.predicted_outcome.upper()} "
            f"(confidence: {self.confidence:.1%})"
        )


# ── Feature Engineering ───────────────────────────────────────

FEATURE_NAMES = [
    "ball_possession_left",      # % possession on left side
    "ball_possession_right",     # % possession on right side
    "ball_territory_left",       # % ball time in left half
    "ball_avg_velocity",         # Average ball speed
    "ball_max_velocity",         # Peak ball speed
    "ball_detection_rate",       # % frames with ball detected
    "player_spread",             # Average inter-player distance
    "pass_count",                # Number of passes detected
    "shot_count",                # Number of shots detected
    "possession_change_count",   # Number of possession turnovers
    "events_per_minute",         # Event frequency
    "avg_players_per_frame",     # Average player count
]


def extract_features(match_state: MatchState) -> np.ndarray:
    """
    Extract ML features from a MatchState.

    This converts the rich match state into a fixed-length
    numerical feature vector for the ML model.

    Args:
        match_state: Unified MatchState from FusionAgent.

    Returns:
        1D numpy array of features (shape: [n_features]).
    """
    stats = match_state.stats

    features = np.array([
        stats.possession_pct.get("left", 0.0),
        stats.possession_pct.get("right", 0.0),
        stats.ball_territory_left_pct,
        stats.ball_avg_velocity,
        stats.ball_max_velocity,
        stats.ball_detection_rate * 100,
        stats.player_spread,
        float(stats.event_counts.get("pass", 0)),
        float(stats.event_counts.get("shot", 0)),
        float(stats.event_counts.get("possession_change", 0)),
        stats.events_per_minute,
        stats.avg_players_per_frame,
    ], dtype=np.float64)

    return features


def extract_features_dict(match_state: MatchState) -> Dict[str, float]:
    """
    Extract features as a named dictionary.

    Args:
        match_state: MatchState object.

    Returns:
        Dictionary mapping feature name → value.
    """
    values = extract_features(match_state)
    return dict(zip(FEATURE_NAMES, values.tolist()))


# ── Synthetic Training Data ───────────────────────────────────

def generate_synthetic_dataset(
    n_samples: int = 500,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic training dataset for the prediction model.

    This creates realistic-looking match statistics with known outcomes.
    For production, replace this with real historical match data.

    Labels: 0 = loss, 1 = draw, 2 = win

    Features are generated to have reasonable correlations with outcomes:
    - Winning teams tend to have more possession, more shots, higher territory
    - Losing teams have lower possession, fewer shots
    - Draws have balanced stats

    Args:
        n_samples: Number of samples to generate.
        random_seed: Random seed for reproducibility.

    Returns:
        Tuple of (X, y) where X is features and y is labels.
    """
    rng = np.random.RandomState(random_seed)

    X = np.zeros((n_samples, len(FEATURE_NAMES)))
    y = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        # Decide outcome
        outcome = rng.choice([0, 1, 2], p=[0.35, 0.25, 0.40])
        y[i] = outcome

        if outcome == 2:  # Win — high possession, more shots, territory
            poss_left = rng.uniform(45, 70)
            territory = rng.uniform(50, 75)
            shots = rng.randint(3, 10)
            passes = rng.randint(10, 30)
            poss_changes = rng.randint(2, 8)
        elif outcome == 0:  # Loss — low possession, fewer shots
            poss_left = rng.uniform(25, 45)
            territory = rng.uniform(25, 50)
            shots = rng.randint(0, 4)
            passes = rng.randint(3, 15)
            poss_changes = rng.randint(5, 15)
        else:  # Draw — balanced
            poss_left = rng.uniform(40, 60)
            territory = rng.uniform(40, 60)
            shots = rng.randint(1, 6)
            passes = rng.randint(6, 20)
            poss_changes = rng.randint(4, 10)

        poss_right = 100 - poss_left - rng.uniform(5, 20)
        poss_right = max(0, poss_right)

        X[i] = [
            poss_left,                              # ball_possession_left
            poss_right,                             # ball_possession_right
            territory,                              # ball_territory_left
            rng.uniform(30, 120),                   # ball_avg_velocity
            rng.uniform(100, 400),                  # ball_max_velocity
            rng.uniform(60, 100),                   # ball_detection_rate
            rng.uniform(200, 800),                  # player_spread
            float(passes),                          # pass_count
            float(shots),                           # shot_count
            float(poss_changes),                    # possession_change_count
            rng.uniform(1, 15),                     # events_per_minute
            rng.uniform(8, 22),                     # avg_players_per_frame
        ]

    logger.info(
        f"Generated synthetic dataset: {n_samples} samples, "
        f"{len(FEATURE_NAMES)} features"
    )
    logger.info(
        f"  Class distribution: win={sum(y==2)}, "
        f"draw={sum(y==1)}, loss={sum(y==0)}"
    )

    return X, y


# ── Prediction Agent ──────────────────────────────────────────

class PredictionAgent:
    """
    Prediction Agent: Predicts match outcomes from match state.

    This agent extracts numerical features from the MatchState,
    feeds them through a trained ML model, and outputs calibrated
    win/draw/loss probabilities.

    Supports two model types:
    - 'logistic': Logistic Regression (fast, interpretable)
    - 'random_forest': Random Forest (higher accuracy)

    Example:
        >>> agent = PredictionAgent(model_type='logistic')
        >>> agent.train()  # Train on synthetic data
        >>> prediction = agent.predict(match_state)
        >>> print(f"Win probability: {prediction.win_probability:.1%}")
    """

    OUTCOME_LABELS = {0: "loss", 1: "draw", 2: "win"}

    def __init__(
        self,
        model_type: str = "logistic",
        random_seed: int = 42,
    ) -> None:
        """
        Initialize the Prediction Agent.

        Args:
            model_type: 'logistic' or 'random_forest'.
            random_seed: Random seed for reproducibility.
        """
        self.model_type = model_type
        self.random_seed = random_seed
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_accuracy: float = 0.0
        self.cv_accuracy: float = 0.0

        logger.info(f"PredictionAgent initialized (model: {model_type})")

    def _create_model(self):
        """Create the ML model based on model_type."""
        if self.model_type == "logistic":
            return LogisticRegression(
                max_iter=1000,
                random_state=self.random_seed,
                C=1.0,
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=self.random_seed,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        n_synthetic: int = 500,
    ) -> Dict[str, float]:
        """
        Train the prediction model.

        If X and y are not provided, generates synthetic training data.

        Args:
            X: Training features (shape: [n_samples, n_features]).
            y: Training labels (0=loss, 1=draw, 2=win).
            n_synthetic: Number of synthetic samples if no data provided.

        Returns:
            Dictionary with training metrics.
        """
        logger.info("=" * 60)
        logger.info("  MODEL TRAINING STARTED")
        logger.info("=" * 60)

        start_time = time.time()

        # Generate synthetic data if none provided
        if X is None or y is None:
            logger.info("  Using synthetic training data...")
            X, y = generate_synthetic_dataset(
                n_samples=n_synthetic,
                random_seed=self.random_seed,
            )

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Create and train model
        self.model = self._create_model()
        self.model.fit(X_scaled, y)

        # Evaluate
        self.training_accuracy = self.model.score(X_scaled, y)
        cv_scores = cross_val_score(
            self._create_model(), X_scaled, y, cv=5, scoring="accuracy"
        )
        self.cv_accuracy = cv_scores.mean()

        self.is_trained = True
        elapsed = time.time() - start_time

        logger.info("=" * 60)
        logger.info("  MODEL TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Model type         : {self.model_type}")
        logger.info(f"  Training samples   : {len(X)}")
        logger.info(f"  Features           : {X.shape[1]}")
        logger.info(f"  Training accuracy  : {self.training_accuracy:.1%}")
        logger.info(f"  CV accuracy (5-fold): {self.cv_accuracy:.1%} "
                     f"(±{cv_scores.std():.1%})")
        logger.info(f"  Training time      : {elapsed:.3f}s")

        return {
            "model_type": self.model_type,
            "training_samples": len(X),
            "training_accuracy": self.training_accuracy,
            "cv_accuracy": self.cv_accuracy,
            "cv_std": cv_scores.std(),
            "training_time": elapsed,
        }

    def predict(self, match_state: MatchState) -> MatchPrediction:
        """
        Predict match outcome from a MatchState.

        Args:
            match_state: Unified MatchState from FusionAgent.

        Returns:
            MatchPrediction with win/draw/loss probabilities.

        Raises:
            RuntimeError: If model is not trained.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Extract and scale features
        features = extract_features(match_state)
        features_dict = extract_features_dict(match_state)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Predict probabilities
        probabilities = self.model.predict_proba(features_scaled)[0]
        predicted_class = self.model.predict(features_scaled)[0]

        # Map to outcomes (classes may not be in 0,1,2 order)
        classes = self.model.classes_
        prob_map = {int(cls): float(prob) for cls, prob in zip(classes, probabilities)}

        win_prob = prob_map.get(2, 0.0)
        draw_prob = prob_map.get(1, 0.0)
        loss_prob = prob_map.get(0, 0.0)

        prediction = MatchPrediction(
            win_probability=win_prob,
            draw_probability=draw_prob,
            loss_probability=loss_prob,
            predicted_outcome=self.OUTCOME_LABELS.get(int(predicted_class), "unknown"),
            confidence=max(win_prob, draw_prob, loss_prob),
            features_used=features_dict,
            model_name=self.model_type,
        )

        logger.info(f"Prediction: {prediction.predicted_outcome.upper()} "
                     f"(win={win_prob:.1%}, draw={draw_prob:.1%}, loss={loss_prob:.1%})")

        return prediction

    def save_model(self, output_path: Optional[str] = None) -> str:
        """
        Save the trained model and scaler to disk.

        Args:
            output_path: Path for the model file.

        Returns:
            Path to saved model.
        """
        if not self.is_trained:
            raise RuntimeError("No trained model to save.")

        if output_path is None:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(MODELS_DIR / f"prediction_{self.model_type}.pkl")

        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "feature_names": FEATURE_NAMES,
            "training_accuracy": self.training_accuracy,
            "cv_accuracy": self.cv_accuracy,
        }

        with open(output_path, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"✓ Model saved to {output_path}")
        return output_path

    def load_model(self, model_path: str) -> None:
        """
        Load a previously saved model.

        Args:
            model_path: Path to the .pkl model file.
        """
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.model_type = model_data["model_type"]
        self.training_accuracy = model_data["training_accuracy"]
        self.cv_accuracy = model_data["cv_accuracy"]
        self.is_trained = True

        logger.info(f"✓ Model loaded from {model_path}")
        logger.info(f"  Type: {self.model_type}, CV accuracy: {self.cv_accuracy:.1%}")

    def save_prediction(
        self,
        prediction: MatchPrediction,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Save a prediction result to JSON.

        Args:
            prediction: MatchPrediction object.
            output_path: Output path. Defaults to output/prediction.json.

        Returns:
            Path to saved file.
        """
        if output_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(OUTPUT_DIR / "prediction.json")

        data = {
            "agent": "PredictionAgent",
            "model_type": self.model_type,
            "training_accuracy": round(self.training_accuracy, 4),
            "cv_accuracy": round(self.cv_accuracy, 4),
            "prediction": prediction.to_dict(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"✓ Prediction saved to {output_path}")
        return output_path

    def get_status(self) -> Dict[str, str]:
        """Get current agent status."""
        return {
            "agent": "PredictionAgent",
            "status": "trained" if self.is_trained else "untrained",
            "model_type": self.model_type,
            "training_accuracy": f"{self.training_accuracy:.1%}" if self.is_trained else "N/A",
            "cv_accuracy": f"{self.cv_accuracy:.1%}" if self.is_trained else "N/A",
        }
