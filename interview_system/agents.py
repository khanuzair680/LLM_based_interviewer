#!/usr/bin/env python3
"""
Interview System Agents
Contains all AI agent definitions for the interview system
"""

from crewai import Agent
from .tools import (
    get_candidate_input_with_retry, 
    check_response_length, 
    log_conversation,
    assess_response_quality, 
    update_competency_coverage,
    format_question_output
)

def create_conductor_agent(llm):
    """Create the Interview Conductor Agent"""
    return Agent(
        role='Interview Conductor',
        goal='Manage interview flow and candidate interaction professionally',
        backstory='''You are an experienced technical interviewer with excellent 
        communication skills. You create a comfortable environment while gathering 
        comprehensive information about candidates.''',
        tools=[get_candidate_input_with_retry, check_response_length, log_conversation],
        verbose=False,
        allow_delegation=False,
        llm=llm
    )

def create_analyzer_agent(llm):
    """Create the Response Analyzer Agent"""
    return Agent(
        role='Response Analyzer',
        goal='Analyze candidate responses for technical depth, communication clarity, and insights',
        backstory='''You are an expert in behavioral and technical assessment with 
        deep understanding of what makes a strong candidate. You identify key strengths, 
        weaknesses, and areas that need further exploration.''',
        tools=[assess_response_quality, update_competency_coverage, log_conversation],
        llm=llm,
        verbose=False,
        allow_delegation=False
    )

def create_generator_agent(llm):
    """Create the Question Generator Agent"""
    return Agent(
        role='Question Generator',
        goal='Generate relevant follow-up questions based on candidate responses',
        backstory='''You are skilled in adaptive questioning techniques and interview 
        psychology. You create insightful follow-up questions that reveal deeper 
        information about candidates.''',
        tools=[format_question_output, log_conversation],
        llm=llm,
        verbose=False,
        allow_delegation=False
    )

class InterviewAgents:
    """Factory class for creating interview agents"""
    
    def __init__(self, llm):
        self.llm = llm
        
    def get_conductor_agent(self):
        """Get Interview Conductor Agent"""
        return create_conductor_agent(self.llm)
    
    def get_analyzer_agent(self):
        """Get Response Analyzer Agent"""
        return create_analyzer_agent(self.llm)
    
    def get_generator_agent(self):
        """Get Question Generator Agent"""
        return create_generator_agent(self.llm)
    
    def get_all_agents(self):
        """Get all agents as a dictionary"""
        return {
            'conductor': self.get_conductor_agent(),
            'analyzer': self.get_analyzer_agent(),
            'generator': self.get_generator_agent()
        }