# AI Tactical Analyst - FIFA 2026 Edition

A comprehensive AI-driven tactical analysis system designed for football matches, specifically targeting the FIFA 2026 World Cup. This multi-agent system processes match video footage, detects events, synthesizes match states, generates tactical insights, predicts outcomes, and provides an interactive conversational copilot.

## System Architecture

The core of the system is built on a 7-agent pipeline. The analytical agents work collaboratively to transform raw video data into actionable insights and predictions.

```mermaid
graph TD
    Input[Input Match Video] --> Perception[Perception Agent: YOLOv8]
    
    subgraph Multi-Agent Processing Pipeline
        Perception -->|Raw Detections| Event[Event Agent: Rules Engine]
        Perception -->|Raw Detections| Fusion[Fusion Agent: Data Unifier]
        Event -->|Passes & Shots| Fusion
        
        Fusion -->|Unified Match State| Reasoning[Reasoning Agent: Tactical Analyzer]
        Fusion -->|Unified Match State| Prediction[Prediction Agent: ML Predictor]
        
        Reasoning -->|Tactical Insights| Memory[Memory Agent: Timeline DB]
        Prediction -->|Win Probabilities| Memory
        Fusion -->|Raw Processed Data| Memory
    end
    
    Memory -->|Aggregated Context| Copilot[Copilot Agent: LLM Base]
    User[End User] <-->|Conversational Q&A| Copilot
```

## Workflow Sequence

The data pipeline runs asynchronously or synchronously across the following distinct phases to construct a robust snapshot of the match dynamics:

```mermaid
sequenceDiagram
    participant User
    participant System
    participant Core Pipeline
    participant Machine Learning
    
    User->>System: Provide video file via CLI/API
    System->>Core Pipeline: Trigger Perception Agent
    Core Pipeline->>Machine Learning: Frame Iteration (YOLOv8)
    Machine Learning-->>Core Pipeline: Extracted Objects (Players, Ball)
    Core Pipeline->>Core Pipeline: Apply Spatial/Temporal Rules (Events)
    Core Pipeline->>Core Pipeline: Synchronize Detections & Entities (Fusion)
    Core Pipeline->>Machine Learning: Distill Tactical Structures (Reasoning)
    Machine Learning-->>Core Pipeline: Generated Insights
    Core Pipeline->>Machine Learning: Calculate Outcomes (Prediction)
    Machine Learning-->>Core Pipeline: Statistical Probabilities
    Core Pipeline->>System: Store artifacts into Memory Store
    System-->>User: Publish Analysis & Interactive Dashboard
    User->>System: Natural Language Query (Copilot)
    System->>Machine Learning: Synthesize Request Context
    Machine Learning-->>User: Conversational AI Response
```

## Project Structure

- `agents/`: Contains the logic for the specialized intelligent agents (Perception, Event, Fusion, Reasoning, Prediction, Memory, Copilot).
- `api/`: FastAPI backend implementation encompassing routing, job stores, and WebSocket pipeline streaming for UI consumption.
- `ui/`: Frontend dashboard built with Vite to render comprehensive analysis data visually through charts and logs.
- `models/`: Directory dedicated to storing neural network weights (e.g., YOLO variants), structured models, and serialized checkpoints.
- `data/`: Ingestion point for raw match footage and systemic configurations.
- `output/`: Persisted memory logs, trained prediction states, annotated videos, and JSON analytical outputs.

## Setup & Installation

### Backend Environment

1. Initialize a virtual environment and install the required Python dependencies:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Unix/macOS
# source venv/bin/activate

pip install -r requirements.txt
```

2. Run the FastAPI development server:
```bash
python -m api.server
```

### Frontend Environment

1. Change directory to the web interface and resolve dependencies:
```bash
cd ui
npm install
```

2. Start the Vite development server:
```bash
npm run dev
```

## Command-Line Usage

The system can be triggered directly from the terminal for comprehensive end-to-end processing without the web interface:

```bash
# General pipeline run with the default model
python main.py --video data/sample_match.mp4

# Run with a capped frame limit and activate the live processing preview
python main.py --video data/sample_match.mp4 --preview --max-frames 200

# Specify backend ML model explicitly and bypass the interactive chat hook
python main.py --video data/sample_match.mp4 --model-type random_forest --no-chat
```

## Technology Stack

- **Computer Vision Framework**: OpenCV, Ultralytics YOLOv8
- **Statistical Subsystems**: NumPy, Scikit-learn
- **Backend Delivery Server**: FastAPI, Uvicorn, WebSockets
- **Interface Generation**: Vite, HTML/CSS/Vanilla JavaScript
