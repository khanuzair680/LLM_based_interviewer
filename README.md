# AI Interview System

An advanced LLM-based Agentic interviewer powered by CrewAI and Ollama, with both command-line and web interfaces.


## Interview Stages

1. **Introduction & Background** - Experience assessment
2. **Technical Experience** - Technical skills evaluation
3. **Problem Solving** - Problem-solving approach analysis
4. **Team Collaboration** - Communication skills assessment
5. **Company Culture** - Cultural fit evaluation

## Prerequisites

1. **Ollama** - Install from [ollama.ai](https://ollama.ai)
2. **Python 3.11+** - Required for running the application
3. **qwen2.5:3b model** - The LLM model used by the system
4. **venv** - set up the venv enviornment and install dependencies there

## Setup Instructions

### 1. Install Ollama and Model

```bash

# Install Ollama (visit ollama.ai for platform-specific instructions)
# Then pull the required model
ollama pull qwen2.5:3b

# Start Ollama server
ollama serve
```

### 2. Install Python Dependencies

```bash
# Navigate to the project directory
cd LLM_based_interviewer

# Install dependencies
pip install -r requirements.txt
```

## Running the Applications

### Streamlit Web Interface (Recommended)

```bash
streamlit run streamlit_app.py
```

The web interface will be available at: `http://localhost:8501`

### Command Line Interface

```bash
python main.py
```

## Architecture

### Core Components

- **InterviewState**: Manages interview session data
- **StreamlitInterviewSystem**: Orchestrates the AI agents
- **Response Analyzer Agent**: Analyzes candidate responses
- **Question Generator Agent**: Creates follow-up questions

### AI Agents

The system uses two specialized CrewAI agents:

1. **Response Analyzer**: 
   - Evaluates technical depth and communication clarity
   - Identifies strengths, weaknesses, and areas for exploration
   - Provides detailed response analysis

2. **Question Generator**:
   - Creates targeted follow-up questions
   - Adapts questions based on response analysis
   - Ensures professional and relevant questioning

### Data Flow

1. Candidate provides response
2. Response Analyzer evaluates the answer
3. Question Generator creates follow-up question
4. System logs conversation and updates progress
5. Process repeats for each interview stage


### Changing LLM Model

Update the model configuration in the `StreamlitInterviewSystem` or `InterviewSystem` class:

```python
self.LLM = LLM(
    model="ollama/your-model:version",
    base_url="http://localhost:11434",
    temperature=0.7,
    num_ctx=4096
)
```