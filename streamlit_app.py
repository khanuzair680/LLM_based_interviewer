#!/usr/bin/env python3
"""
Streamlit-based AI Interview System
Web interface for the LLM-based Agentic interviewer
"""

import streamlit as st
import json
import os
import uuid
from datetime import datetime
from typing import Dict, List, Any, Tuple
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from crewai import LLM

# Page configuration
st.set_page_config(
    page_title="AI Interview System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set environment variables for LiteLLM/CrewAI compatibility
os.environ["OPENAI_API_KEY"] = "not-needed"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_LOG"] = "DEBUG"
os.environ["OLLAMA_HOST"] = "http://localhost:11434"


INTERVIEW_STAGES = [
    {
        "stage": "Introduction & Background",
        "initial_question": "Tell me about yourself and what drew you to apply for this position.",
        "focus": "experience"
    },
    {
        "stage": "Technical Experience", 
        "initial_question": "Can you describe a challenging technical project you've worked on recently?",
        "focus": "technical_skills"
    },
    {
        "stage": "Problem Solving",
        "initial_question": "Walk me through how you would approach debugging a system that's running slowly in production.",
        "focus": "problem_solving"
    },
    {
        "stage": "Team Collaboration",
        "initial_question": "Describe a time when you had to work with a difficult team member or stakeholder.",
        "focus": "communication"
    },
    {
        "stage": "Company Culture",
        "initial_question": "What kind of work environment helps you perform your best?",
        "focus": "cultural_fit",
    }
]

class InterviewState:
    def __init__(self, candidate_name: str = "", position: str = "", current_stage: int = 0, 
                 conversation_history: List[Dict] = None, competency_coverage: Dict[str, bool] = None,
                 candidate_insights: Dict[str, Any] = None, start_time: datetime = None, session_id: str = None):
        self.candidate_name = candidate_name
        self.position = position
        self.current_stage = current_stage
        self.session_id = session_id or str(uuid.uuid4())
        
        if conversation_history is None:
            self.conversation_history = []
        else:
            self.conversation_history = conversation_history
            
        if competency_coverage is None:
            self.competency_coverage = {
                "technical_skills": False,
                "problem_solving": False,
                "communication": False,
                "experience": False,
                "cultural_fit": False
            }
        else:
            self.competency_coverage = competency_coverage
            
        if candidate_insights is None:
            self.candidate_insights = {
                "strengths": [],
                "weaknesses": [],
                "technical_level": "unknown",
                "confidence_level": "unknown"
            }
        else:
            self.candidate_insights = candidate_insights
            
        if start_time is None:
            self.start_time = datetime.now()
        else:
            self.start_time = start_time

# Agent tools
@tool
def log_conversation(speaker: str, message: str, analysis: str = "") -> str:
    """Log conversation entries with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = f"[{timestamp}] {speaker}: {message}"
    if analysis:
        log_entry += f"\n    Analysis: {analysis}"
    return log_entry

@tool
def assess_response_quality(response: str, context: str) -> Dict[str, Any]:
    """Assess the quality and content of a candidate's response"""
    assessment = {
        "length": len(response.split()),
        "contains_examples": "example" in response.lower() or "project" in response.lower(),
        "technical_terms": sum(1 for word in ["algorithm", "database", "API", "framework", "system"] 
                              if word in response.lower()),
        "confidence_indicators": sum(1 for phrase in ["I am confident", "I have experience", "I successfully"] 
                                   if phrase.lower() in response.lower()),
        "uncertainty_indicators": sum(1 for phrase in ["I'm not sure", "maybe", "I think"] 
                                    if phrase.lower() in response.lower())
    }
    return assessment

@tool
def update_competency_coverage(competency: str, covered: bool) -> str:
    """Update competency tracking"""
    return f"Updated {competency}: {'✓ Covered' if covered else '✗ Not Covered'}"

class StreamlitInterviewSystem:
    def __init__(self):
        if 'interview_system' not in st.session_state:
            # Initialize LLM using CrewAI's LLM class with ollama provider
            self.LLM = LLM(
                model="ollama/qwen2.5:3b",
                base_url="http://localhost:11434",
                temperature=0.7,
                num_ctx=4096
            )
            self.setup_agents()
            st.session_state.interview_system = self
        else:
            return st.session_state.interview_system
    
    def setup_agents(self):
        
        # Response Analyzer Agent
        self.analyzer_agent = Agent(
            role='Response Analyzer',
            goal='Analyze candidate responses for technical depth, communication clarity, and insights',
            backstory='''You are an expert in behavioral and technical assessment with 
            deep understanding of what makes a strong candidate. You identify key strengths, 
            weaknesses, and areas that need further exploration.''',
            tools=[assess_response_quality, update_competency_coverage, log_conversation],
            llm=self.LLM,
            verbose=False,
            allow_delegation=False
        )
        
        # Question Generator Agent
        self.generator_agent = Agent(
            role='Question Generator',
            goal='Generate relevant follow-up questions based on candidate responses',
            backstory='''You are skilled in adaptive questioning techniques and interview 
            psychology. You create insightful follow-up questions that reveal deeper 
            information about candidates.''',
            tools=[log_conversation],
            llm=self.LLM,
            verbose=False,
            allow_delegation=False
        )
    
    def create_analysis_task(self, response: str, stage_info: Dict) -> Task:
        return Task(
            description=f'''
            Analyze this candidate response: "{response}"
            
            Interview stage: {stage_info['stage']}
            Stage focus: {stage_info['focus']}
            
            Provide analysis covering:
            1. Technical depth and accuracy (if applicable)
            2. Communication clarity and structure
            3. Specific examples and concrete details
            4. Areas that need clarification or deeper exploration
            5. Overall assessment of the response quality
            
            Format your analysis clearly with specific observations.
            ''',
            agent=self.analyzer_agent,
            expected_output="Detailed analysis of the candidate's response with specific insights and recommendations for follow-up"
        )
    
    def create_question_generation_task(self, stage_info: Dict) -> Task:
        return Task(
            description=f'''
            You will receive analysis of the candidate's response from the previous task.
            Based on that analysis, generate ONE targeted follow-up question.
            
            Interview stage: {stage_info['stage']}
            Stage focus: {stage_info['focus']}
            
            The follow-up question should:
            1. Address the most important gap or opportunity identified in the analysis
            2. Be appropriate for the {stage_info['stage']} interview stage  
            3. Help assess {stage_info['focus']} competency
            4. Be clear and professional
            
            Provide only the follow-up question without additional formatting or explanation.
            Keep the question professional and appropriate for a technical interview.
            ''',
            agent=self.generator_agent,
            expected_output="One well-crafted follow-up question"
        )

    def analyze_and_generate_followup(self, response: str, stage_info: Dict) -> Tuple[str, str]:
        """Analyze response and generate follow-up question"""
        try:
            with st.spinner(" AI agents are analyzing your response..."):
                # Create tasks, tasks dependencies adn run crew
                analysis_task = self.create_analysis_task(response, stage_info)
                generation_task = self.create_question_generation_task(stage_info)
                
                generation_task.context = [analysis_task]
           
                crew = Crew(
                    agents=[self.analyzer_agent, self.generator_agent],
                    tasks=[analysis_task, generation_task],
                    process=Process.sequential,
                    verbose=False
                )
                
                result = crew.kickoff()
                
                analysis = analysis_task.output.raw if hasattr(analysis_task.output, 'raw') else str(analysis_task.output)
                follow_up = generation_task.output.raw if hasattr(generation_task.output, 'raw') else str(generation_task.output)
                
                return analysis, follow_up
                
        except Exception as e:
            st.error(f"Error in AI analysis: {str(e)}")
            return f"Error in analysis: {str(e)}", "Could you please elaborate on your previous response?"

# Initialize session state
def init_session_state():
    """Initialize session state variables includes interview state object for interview data, flow control between initial and followup,
     retry logic, and AI analysis tool """
    
    if 'interview_state' not in st.session_state:
        st.session_state.interview_state = None
    
    if 'current_stage' not in st.session_state:
        st.session_state.current_stage = 0
    
    if 'waiting_for_followup' not in st.session_state:
        st.session_state.waiting_for_followup = False
    
    # if 'last_analysis' not in st.session_state:
    #     st.session_state.last_analysis = ""
    
    if 'last_followup' not in st.session_state:
        st.session_state.last_followup = ""
    
    if 'interview_completed' not in st.session_state:
        st.session_state.interview_completed = False
    
    if 'retry_mode' not in st.session_state:
        st.session_state.retry_mode = False
    
    if 'original_response' not in st.session_state:
        st.session_state.original_response = ""
    
    if 'original_word_count' not in st.session_state:
        st.session_state.original_word_count = 0
    
    if 'stage_skipped' not in st.session_state:
        st.session_state.stage_skipped = False
    
    if 'followup_retry_mode' not in st.session_state:
        st.session_state.followup_retry_mode = False
    
    if 'followup_original_response' not in st.session_state:
        st.session_state.followup_original_response = ""
    
    if 'followup_original_word_count' not in st.session_state:
        st.session_state.followup_original_word_count = 0

def render_sidebar():
    """Render the sidebar with interview progress"""
    st.sidebar.title("AI Interview System")
    
    if st.session_state.interview_state:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Interview Progress")
        
        state = st.session_state.interview_state
        st.sidebar.markdown(f"**Candidate:** {state.candidate_name}")
        st.sidebar.markdown(f"**Position:** {state.position}")
        
        # Progress bar
        progress = st.session_state.current_stage / len(INTERVIEW_STAGES)
        st.sidebar.progress(progress)
        st.sidebar.markdown(f"**Stage:** {st.session_state.current_stage + 1}/{len(INTERVIEW_STAGES)}")
        
        # Competency coverage
        st.sidebar.markdown("### 🎯 Competency Coverage")
        for competency, covered in state.competency_coverage.items():
            icon = "✅" if covered else "⭕"
            st.sidebar.markdown(f"{icon} {competency.replace('_', ' ').title()}")
        
        # Interview stages
        st.sidebar.markdown("### 📋 Interview Stages")
        for i, stage in enumerate(INTERVIEW_STAGES):
            if i == st.session_state.current_stage:
                st.sidebar.markdown(f"** {stage['stage']}** (Current)")
            elif i < st.session_state.current_stage:
                st.sidebar.markdown(f"✅ {stage['stage']}")
            else:
                st.sidebar.markdown(f"⭕ {stage['stage']}")
    
    st.sidebar.markdown("---")
    
    # Restart interview option
    if st.session_state.interview_state:
        if st.sidebar.button("🔄 Start New Interview", use_container_width=True):
            # Clear all session state
            for key in list(st.session_state.keys()):
                if key != 'interview_system':  # Keep the system to avoid re-initialization
                    del st.session_state[key]
            st.rerun()
    
    st.sidebar.markdown("###  Instructions")
    st.sidebar.markdown("1. Start a new interview")
    st.sidebar.markdown("2. Answer each question thoughtfully")
    st.sidebar.markdown("3. Respond to AI follow-up questions") 
    st.sidebar.markdown("4. Progress through all stages")
    st.sidebar.markdown("5. Review your interview summary")

def start_interview_page():
    """Render the start interview page"""
    st.title("🎯 Start New Interview")
    st.markdown("Welcome to the AI-powered interview system! Please provide your information to begin.")
    
    with st.form("start_interview_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            candidate_name = st.text_input("Candidate Name", placeholder="Enter your full name")
        
        with col2:
            position = st.text_input("Position", placeholder="Enter the job position")
        
        submitted = st.form_submit_button(" Start Interview", use_container_width=True)
        
        if submitted:
            if candidate_name.strip() and position.strip():
                # Initialize interview state
                st.session_state.interview_state = InterviewState(
                    candidate_name=candidate_name.strip(),
                    position=position.strip()
                )
                st.session_state.current_stage = 0
                st.session_state.waiting_for_followup = False
                st.session_state.interview_completed = False
                st.session_state.retry_mode = False
                st.session_state.original_response = ""
                st.session_state.original_word_count = 0
                st.session_state.stage_skipped = False
                #st.session_state.last_analysis = ""
                st.session_state.last_followup = ""
                st.session_state.followup_retry_mode = False
                st.session_state.followup_original_response = ""
                st.session_state.followup_original_word_count = 0
                
                st.success(f" Interview started for {candidate_name}!")
                st.balloons()
                st.rerun()
            else:
                st.error("Please enter both candidate name and position.")

def process_final_response(final_response: str, stage_info: Dict, state: InterviewState):
    """Process the final response and decide whether to generate follow-up or skip"""
    word_count = len(final_response.split())
    
    # Log the initial exchange
    state.conversation_history.append({
        'stage': stage_info['stage'],
        'question': stage_info['initial_question'],
        'response': final_response,
        'timestamp': datetime.now().isoformat()
    })
    
    if word_count >= 10:
        st.info(" Generating follow-up question for this stage...")
        
        # Initialize interview system if needed
        if 'interview_system' not in st.session_state:
            st.session_state.interview_system = StreamlitInterviewSystem()
        
        interview_system = st.session_state.interview_system
        
        try:
            # Generate analysis and follow-up
            analysis, follow_up = interview_system.analyze_and_generate_followup(final_response, stage_info)
            
            #st.session_state.last_analysis = analysis
            st.session_state.last_followup = follow_up
            st.session_state.waiting_for_followup = True
            st.session_state.stage_skipped = False
            
            st.rerun()
            
        except Exception as e:
            st.error(f" Error in stage processing: {str(e)}")
            # Skip this stage on error
            st.session_state.stage_skipped = True
            st.session_state.waiting_for_followup = True
            
            # Add skip reason to conversation history
            if state.conversation_history:
                state.conversation_history[-1]['skip_reason'] = f'Error in AI processing: {str(e)}'
            
            st.rerun()
    else:
        # Response too brief - skip AI analysis
        st.session_state.stage_skipped = True
        st.session_state.waiting_for_followup = True
        
        # Add skip reason to conversation history
        if state.conversation_history:
            state.conversation_history[-1]['skip_reason'] = 'Initial response too brief'
        
        st.rerun()

def complete_stage_with_followup(final_followup_response: str, stage_info: Dict, state: InterviewState):
    """Complete the current stage with the follow-up response"""
    # Log follow-up response
    state.conversation_history.append({
        'stage': f"{stage_info['stage']} - Follow-up",
        'question': st.session_state.last_followup,
        'response': final_followup_response,
        'timestamp': datetime.now().isoformat()
    })
    
    # Update competency coverage
    state.competency_coverage[stage_info['focus']] = True
    
    st.success("\n Stage completed successfully")
    
    # Move to next stage
    st.session_state.current_stage += 1
    st.session_state.waiting_for_followup = False
    
    if st.session_state.current_stage >= len(INTERVIEW_STAGES):
        st.session_state.interview_completed = True
        st.success(" Interview completed! Check the summary page.")
    else:
        st.success(" Moving to the next stage!")
    
    st.rerun()

def interview_chat_page():
    """Render the main interview chat page"""
    st.title(" Interview Chat")
    
    state = st.session_state.interview_state
    current_stage_idx = st.session_state.current_stage
    
    if current_stage_idx >= len(INTERVIEW_STAGES):
        st.session_state.interview_completed = True
        return
    
    stage_info = INTERVIEW_STAGES[current_stage_idx]
    
    # Display current stage
    st.markdown(f"##  Stage {current_stage_idx + 1}: {stage_info['stage']}")
    
    if not st.session_state.waiting_for_followup:
        if st.session_state.retry_mode:
            st.warning(f"Your previous response was quite brief.")
            st.info("Could you please provide more details about your experience? This will help us understand you better.")
            st.markdown("### Same Question:")
        else:
            st.markdown("### Interviewer Question:")
        
        st.info(stage_info['initial_question'])
        
        # Response input
        with st.form("response_form", clear_on_submit=True):
            if st.session_state.retry_mode:
                response = st.text_area(
                    "Please elaborate (provide more details):",
                    placeholder="Please provide more detailed response here...",
                    height=150
                )
                submit_text = "Submit Elaborated Response"
            else:
                response = st.text_area(
                    "Your Response:",
                    placeholder="Please provide a detailed response here...",
                    height=150
                )
                submit_text = "Submit Response"
            
            submitted = st.form_submit_button(submit_text, use_container_width=True)
            
            if submitted:
                if response.strip():
                    word_count = len(response.strip().split())
                    
                    if not st.session_state.retry_mode and word_count < 10 and word_count > 0:
                        # First time - brief response, enter retry mode
                        st.session_state.retry_mode = True
                        st.session_state.original_response = response.strip()
                        st.session_state.original_word_count = word_count
                        st.rerun()
                        
                    elif st.session_state.retry_mode:
                        # This is the retry response
                        final_response = ""
                        
                        if response and len(response.split()) > st.session_state.original_word_count:
                            st.success(f"Thank you for the additional details ({len(response.split())} words)")
                            final_response = response.strip()
                        elif response:
                            st.info("Using your elaborated response.")
                            final_response = response.strip()
                        else:
                            st.info(" No additional response provided, continuing with original answer.")
                            final_response = st.session_state.original_response
                        
                        st.session_state.retry_mode = False
                        st.session_state.original_response = ""
                        st.session_state.original_word_count = 0
                        
                        process_final_response(final_response, stage_info, state)
                        
                    elif not response.strip():
                        st.error(" No response detected. Please provide a response.")
                        
                    else:
                        # Good response (>= 10 words on first try)
                        process_final_response(response.strip(), stage_info, state)
                        
                else:
                    if st.session_state.retry_mode:
                        st.info(" No additional response provided, continuing with original answer.")
                        final_response = st.session_state.original_response
                        
                        # Reset retry mode
                        st.session_state.retry_mode = False
                        st.session_state.original_response = ""
                        st.session_state.original_word_count = 0
                        
                        process_final_response(final_response, stage_info, state)
                    else:
                        st.error("Please provide a response to continue.")
    
    else:
        if st.session_state.stage_skipped:
            st.warning(" Response too brief - Skipping AI analysis and moving to next stage")
            
            # Move to next stage immediately
            st.session_state.current_stage += 1
            st.session_state.waiting_for_followup = False
            st.session_state.stage_skipped = False
            
            if st.session_state.current_stage >= len(INTERVIEW_STAGES):
                st.session_state.interview_completed = True
                st.success(" Interview completed! Check the summary page.")
            
            st.rerun()
        else:
            # Show analysis and follow-up question
            # st.markdown("###  AI Analysis:")
            # st.markdown(st.session_state.last_analysis)
            
            # Check if we're in followup retry mode
            if st.session_state.followup_retry_mode:
                st.warning(f" Your previous follow-up response was quite brief.")
                st.info(" Could you please provide more details? This helps us better understand your experience.")
                st.markdown("### Follow-up Question:")
            else:
                st.markdown("### Follow-up Question:")
            
            st.info(st.session_state.last_followup)
            
            # Follow-up response
            with st.form("followup_form", clear_on_submit=True):
                if st.session_state.followup_retry_mode:
                    followup_response = st.text_area(
                        "Please elaborate (provide more details):",
                        placeholder="Please provide more detailed response here...",
                        height=120
                    )
                    submit_text = "Submit"
                else:
                    followup_response = st.text_area(
                        "Your Follow-up Response:",
                        placeholder="Please respond to the follow-up question...",
                        height=120
                    )
                    submit_text = "Submit"
                
                submitted = st.form_submit_button(submit_text, use_container_width=True)
                
                if submitted:
                    if followup_response.strip():
                        word_count = len(followup_response.strip().split())
                        
                        if not st.session_state.followup_retry_mode and word_count < 10 and word_count > 0:
                            # First time - brief follow-up response, enter retry mode
                            st.session_state.followup_retry_mode = True
                            st.session_state.followup_original_response = followup_response.strip()
                            st.session_state.followup_original_word_count = word_count
                            st.rerun()
                            
                        elif st.session_state.followup_retry_mode:
                            # This is the retry follow-up response
                            final_followup_response = ""
                            
                            if followup_response and len(followup_response.split()) > st.session_state.followup_original_word_count:
                                st.success(f" Thank you for the additional details ({len(followup_response.split())} words)")
                                final_followup_response = followup_response.strip()
                            elif followup_response:
                                st.info("Using your elaborated follow-up response.")
                                final_followup_response = followup_response.strip()
                            else:
                                st.info(" No additional response provided, continuing with original follow-up answer.")
                                final_followup_response = st.session_state.followup_original_response
                            
                            st.session_state.followup_retry_mode = False
                            st.session_state.followup_original_response = ""
                            st.session_state.followup_original_word_count = 0
                            
                            complete_stage_with_followup(final_followup_response, stage_info, state)
                            
                        elif not followup_response.strip():
                            st.error(" No response detected. Please provide a response.")
                            
                        else:
                            # Good follow-up response (>= 10 words on first try)
                            complete_stage_with_followup(followup_response.strip(), stage_info, state)
                            
                    else:
                        if st.session_state.followup_retry_mode:
                            st.info(" No additional response provided, continuing with original follow-up answer.")
                            final_followup_response = st.session_state.followup_original_response
                            
                            st.session_state.followup_retry_mode = False
                            st.session_state.followup_original_response = ""
                            st.session_state.followup_original_word_count = 0
                            
                            complete_stage_with_followup(final_followup_response, stage_info, state)
                        else:
                            st.error("Please provide a follow-up response to continue.")

def interview_summary_page():
    """Render the interview summary page"""
    st.title(" Interview Summary")
    
    if not st.session_state.interview_state:
        st.warning("No interview data available. Please start an interview first.")
        return
    
    state = st.session_state.interview_state
    end_time = datetime.now()
    duration = end_time - state.start_time
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Duration", f"{duration.total_seconds() / 60:.1f} min")
    
    with col2:
        completed_stages = len([k for k, v in state.competency_coverage.items() if v])
        st.metric("Stages Completed", f"{completed_stages}/5")
    
    with col3:
        st.metric("Total Responses", len(state.conversation_history))
    
    with col4:
        completion_rate = (completed_stages / 5) * 100
        st.metric("Completion Rate", f"{completion_rate:.0f}%")
    
    # Detailed information
    st.markdown("## Candidate Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Name:** {state.candidate_name}")
        st.markdown(f"**Position:** {state.position}")
    
    with col2:
        st.markdown(f"**Start Time:** {state.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        st.markdown(f"**Session ID:** {state.session_id}")
    
    # Competency coverage
    st.markdown("## Competency Coverage")
    
    for competency, covered in state.competency_coverage.items():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{competency.replace('_', ' ').title()}**")
        with col2:
            if covered:
                st.success(" Covered")
            else:
                st.error(" Not Covered")
    
    # Conversation history
    if state.conversation_history:
        st.markdown("##  Conversation History")
        
        for i, entry in enumerate(state.conversation_history):
            title = f"{entry['stage']} - Entry {i+1}"
            if 'skip_reason' in entry:
                title += " ( Skipped)"
            
            with st.expander(title):
                if 'question' in entry:
                    st.markdown(f"**Question:** {entry['question']}")
                st.markdown(f"**Response:** {entry['response']}")
                st.markdown(f"**Timestamp:** {entry['timestamp']}")
                
                if 'skip_reason' in entry:
                    st.warning(f"**Skipped:** {entry['skip_reason']}")
    
    # Export functionality
    st.markdown("## Export Data")
    
    if st.button("Download Interview Data", use_container_width=True):
        export_data = {
            'candidate_info': {
                'name': state.candidate_name,
                'position': state.position,
                'interview_date': state.start_time.isoformat(),
                'session_id': state.session_id
            },
            'competency_coverage': state.competency_coverage,
            'conversation_history': state.conversation_history,
            'metadata': {
                'stages_completed': len([k for k, v in state.competency_coverage.items() if v]),
                'total_stages': len(INTERVIEW_STAGES),
                'export_timestamp': datetime.now().isoformat()
            }
        }
        
        st.download_button(
            label=" Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"interview_{state.candidate_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

def main():
    """Main application"""
    init_session_state()
    render_sidebar()
    
    # Main content area
    if not st.session_state.interview_state:
        start_interview_page()
    elif st.session_state.interview_completed:
        interview_summary_page()
    else:
        interview_chat_page()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        " AI Interview System"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()