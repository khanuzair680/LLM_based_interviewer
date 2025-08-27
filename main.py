#!/usr/bin/env python3
"""
AI Interview Agent System using CrewAI and Ollama
A complete interview system with 3 agents: Conductor, Analyzer, and Question Generator
"""

import json
import time
import os
from datetime import datetime
from typing import Dict, List, Any
from crewai import Crew, Process
from crewai import LLM
from interview_system import InterviewAgents, InterviewTasks
from interview_system.tools import get_initial_candidate_input_with_retry

# Set environment variables for LiteLLM/CrewAI compatibility
os.environ["OPENAI_API_KEY"] = "not-needed"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_LOG"] = "DEBUG"
os.environ["OLLAMA_HOST"] = "http://localhost:11434"

# Configure Ollama LLM using langchain_ollama

# Data structures
class InterviewState:
    def __init__(self, candidate_name: str = "", position: str = "", current_stage: int = 0, 
                 conversation_history: List[Dict] = None, competency_coverage: Dict[str, bool] = None,
                 candidate_insights: Dict[str, Any] = None, start_time: datetime = None):
        self.candidate_name = candidate_name
        self.position = position
        self.current_stage = current_stage
        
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

# Interview Stages Configuration

# Interview stages and questions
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
        "focus": "cultural_fit"
    }
]

class InterviewSystem:
    def __init__(self):
        self.state = InterviewState()
        # Initialize LLM using CrewAI's LLM class with ollama provider
        self.LLM = LLM(
            model="ollama/qwen2.5:3b",
            base_url="http://localhost:11434",
            temperature=0.7,
            num_ctx=4096
        )
        # Test LLM connection
        self.test_llm_connection()
        self.setup_agents_and_tasks()
    
    def test_llm_connection(self):
        """Test if LLM connection works"""
        try:
            print(" Testing LLM connection...")
            # CrewAI LLM doesn't have invoke, skip direct test
            print(" LLM initialized - will test during agent execution")
        except Exception as e:
            print(f" LLM connection failed: {e}")
            raise

    def setup_agents_and_tasks(self):
        """Initialize agents and tasks using modular system"""
        # Create agent factory
        self.agent_factory = InterviewAgents(self.LLM)
        
        # Get all agents
        agents = self.agent_factory.get_all_agents()
        self.conductor_agent = agents['conductor']
        self.analyzer_agent = agents['analyzer'] 
        self.generator_agent = agents['generator']
        
        # Create task factory
        self.task_factory = InterviewTasks(agents)
    
    def run_interview_cycle(self, initial_response: str, stage_info: Dict) -> Dict:
        """Run one complete interview cycle with analysis and follow-up"""
        
        print(f"\n Processing response for stage: {stage_info['stage']}")
        
        # Create tasks using the task factory
        tasks = self.task_factory.create_sequential_tasks(initial_response, stage_info)
        analysis_task, generation_task, conductor_task = tasks
        
        # Create and run crew
        crew = Crew(
            agents=[self.analyzer_agent, self.generator_agent, self.conductor_agent],
            tasks=tasks,
            process=Process.sequential,
            verbose=False
        )
        
        try:
            print(" Analyzing response and generating follow-up...")
            result = crew.kickoff()

            follow_up_response = ""
            if hasattr(conductor_task, 'output') and conductor_task.output:
                follow_up_response = conductor_task.output.raw if hasattr(conductor_task.output, 'raw') else str(conductor_task.output)
            
            print(f"✅ Follow-up completed for stage: {stage_info['stage']}")
            
            return {
                'success': True,
                'analysis': analysis_task.output.raw if hasattr(analysis_task.output, 'raw') else str(analysis_task.output),
                'follow_up_response': conductor_task.output.raw if hasattr(conductor_task.output, 'raw') else str(conductor_task.output)
            }
            
        except Exception as e:
            print(f" Error in crew execution: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def start_interview(self):
        """Main interview flow"""
        print("=" * 60)
        print(" AI INTERVIEW SYSTEM")
        print("=" * 60)
        
        # Get candidate information
        self.state.candidate_name = input("Enter candidate's name: ").strip()
        self.state.position = input("Enter position: ").strip()
        
        print(f"\n Welcome {self.state.candidate_name}!")
        print(f"Interview for: {self.state.position}")
        print(f"Start time: {self.state.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run through each interview stage
        for stage_idx, stage_info in enumerate(INTERVIEW_STAGES):
            print(f"\n{'='*60}")
            print(f" STAGE {stage_idx + 1}: {stage_info['stage']}")
            print(f"{'='*60}")

                      
            # Ask initial question with retry capability
            initial_response = get_initial_candidate_input_with_retry(stage_info['initial_question'])
 
            #initial_response = input(" Candidate: ").strip()
            
            if not initial_response or initial_response == "No response provided":
                print("  No response provided, moving to next stage...")
                continue
            
            # Log the initial exchange
            self.state.conversation_history.append({
                'stage': stage_info['stage'],
                'question': stage_info['initial_question'],
                'response': initial_response,
                'timestamp': datetime.now().isoformat()
            })

            if len(initial_response.split()) > 10:
                print(f" Generating follow-up question for: {stage_info['stage']}")
                # Process through crew for follow-up
                cycle_result = self.run_interview_cycle(initial_response, stage_info)
                
                if cycle_result['success']:
                    print("\n Stage completed successfully")
                    
                    # Log follow-up exchange if available
                    if 'follow_up_response' in cycle_result:
                        self.state.conversation_history.append({
                            'stage': f"{stage_info['stage']} - Follow-up",
                            'analysis': cycle_result.get('analysis', ''),
                            'follow_up_response': cycle_result['follow_up_response'],
                            'timestamp': datetime.now().isoformat()
                        })
                    
                    # Update competency coverage
                    self.state.competency_coverage[stage_info['focus']] = True
                    
                else:
                    print(f" Error in stage processing: {cycle_result.get('error', 'Unknown error')}")
            else:
                print(f"  Response too brief - Skipping AI analysis and moving to next stage")
                
                # Update the last logged entry to show it was skipped
                self.state.conversation_history[-1]['skip_reason'] = f'Initial response too brief)'
   
            # Brief pause between stages
            time.sleep(1)
        
        self.conclude_interview()
    
    def conclude_interview(self):
        """Wrap up the interview"""
        print(f"\n{'='*60}")
        print("🎯 INTERVIEW SUMMARY")
        print(f"{'='*60}")
        
        end_time = datetime.now()
        duration = end_time - self.state.start_time
        
        print(f"Candidate: {self.state.candidate_name}")
        print(f"Position: {self.state.position}")
        print(f"Duration: {duration.total_seconds() / 60:.1f} minutes")
        print(f"Stages completed: {len([k for k, v in self.state.competency_coverage.items() if v])}/5")
        
        print(f"\n Competency Coverage:")
        for competency, covered in self.state.competency_coverage.items():
            status = " Covered" if covered else " Not Covered"
            print(f"  {competency.replace('_', ' ').title()}: {status}")
        
        print(f"\n Interview data saved to memory")
        print(f"Total conversation entries: {len(self.state.conversation_history)}")
        
        # Export option
        export_choice = input("\n Export interview data to JSON file? (y/n): ").strip().lower()
        if export_choice == 'y':
            self.export_interview_data()
        
        print("\n Interview completed successfully!")
        print("Thank you for using the AI Interview System!")
    
    def export_interview_data(self):
        """Export interview data to JSON file"""
        try:
            filename = f"interview_{self.state.candidate_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            export_data = {
                'candidate_info': {
                    'name': self.state.candidate_name,
                    'position': self.state.position,
                    'interview_date': self.state.start_time.isoformat()
                },
                'competency_coverage': self.state.competency_coverage,
                'conversation_history': self.state.conversation_history,
                'metadata': {
                    'stages_completed': len([k for k, v in self.state.competency_coverage.items() if v]),
                    'total_stages': len(INTERVIEW_STAGES),
                    'export_timestamp': datetime.now().isoformat()
                }
            }
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f" Interview data exported to: {filename}")
            
        except Exception as e:
            print(f"Error exporting data: {e}")

def main():
    """Main entry point"""
    try:
        # Test Ollama connection
        print(" Testing Ollama connection...")
        
        # Start interview system
        interview_system = InterviewSystem()
        interview_system.start_interview()
        
    except Exception as e:
        print(f" Error starting interview system: {e}")


if __name__ == "__main__":
    main()