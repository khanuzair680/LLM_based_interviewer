#!/usr/bin/env python3
"""
Interview System Tasks
Contains all task creation functions for the interview system
"""

from typing import Dict
from crewai import Task

class InterviewTasks:
    """Factory class for creating interview tasks"""
    
    def __init__(self, agents):
        """Initialize with agent instances"""
        self.conductor_agent = agents['conductor']
        self.analyzer_agent = agents['analyzer']
        self.generator_agent = agents['generator']
    
    def create_analysis_task(self, response: str, stage_info: Dict) -> Task:
        """Create task for analyzing candidate response"""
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
        """Create task for generating follow-up questions"""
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
            
            Provide:
            - The follow-up question
            - Brief rationale for why this question is valuable
            
            Keep the question professional and appropriate for a technical interview.
            ''',
            agent=self.generator_agent,
            expected_output="One well-crafted follow-up question with clear rationale"
        )
    
    def create_conductor_task(self) -> Task:
        """Create task for delivering question to candidate"""
        return Task(
            description='''
            You are conducting a follow-up interview question. Your task is simple and must be completed in exactly these steps:
            
            STEP 1: Extract the follow-up question from the previous task's output
            STEP 2: Use the get_candidate_input_with_retry tool with the extracted question as the prompt parameter
            STEP 3: Return the candidate's response exactly as received from the tool
            STEP 4: STOP - Do not ask any additional questions or take any other actions
            
            CRITICAL INSTRUCTIONS:
            - Use ONLY the get_candidate_input_with_retry tool (not get_candidate_input)
            - The tool will automatically handle short responses by asking for elaboration once
            - After the tool returns a response, your task is COMPLETE
            - Do not engage in conversation beyond using the tool once
            - Do not ask follow-up questions to the follow-up question
            - Return the response immediately and end your task
            
            Example workflow:
            1. Previous task output: "Ask: Tell me about your experience with databases"
            2. You use: get_candidate_input_with_retry("Tell me about your experience with databases")
            3. Tool returns: "I have 3 years experience with PostgreSQL and MySQL..."
            4. You return: "I have 3 years experience with PostgreSQL and MySQL..." and STOP
            ''',
            agent=self.conductor_agent,
            expected_output="The candidate's exact response to the follow-up question (after any retry handling by the tool)"
        )
    
    def create_sequential_tasks(self, response: str, stage_info: Dict) -> list:
        """Create a sequence of tasks for complete interview cycle"""
        analysis_task = self.create_analysis_task(response, stage_info)
        generation_task = self.create_question_generation_task(stage_info)
        conductor_task = self.create_conductor_task()
        
        # Set up task dependencies
        generation_task.context = [analysis_task]
        conductor_task.context = [generation_task]
        
        return [analysis_task, generation_task, conductor_task]