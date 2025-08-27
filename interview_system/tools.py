#!/usr/bin/env python3
"""
Interview System Tools
Contains all the tools that AI agents can use during the interview process
"""

from datetime import datetime
from typing import Dict, List, Any
from crewai.tools import tool

@tool
def check_response_length(response: str) -> Dict[str, Any]:
    """Check if response meets minimum length requirements"""
    word_count = len(response.split())
    char_count = len(response.strip())
    
    return {
        "word_count": word_count,
        "character_count": char_count,
        "is_adequate": word_count >= 10,
        "is_empty": char_count == 0,
        "quality_assessment": "adequate" if word_count >= 10 else "too_brief" if word_count > 0 else "empty"
    }

@tool
def get_candidate_input_with_retry(prompt: str) -> str:
    """Get input from candidate via console with retry for short responses"""
    print(f"\n Follow-up Question: {prompt}")
    print("-" * 50)
    response = input(" Candidate: ").strip()
    
    # Check if response is too short (less than 10 words) and not empty
    word_count = len(response.split())
    if word_count < 10 and word_count > 0:
        print(f" Your response seems quite brief.")
        print("Could you please provide more details? This helps us better understand your experience.")
        print(f"Same question: {prompt}")
        print("-" * 50)
        retry_response = input("👤 Candidate (elaborated): ").strip()
        
        # Use retry response if provided and it's longer, otherwise keep original
        if retry_response and len(retry_response.split()) > word_count:
            print(f" Thank you for the additional details ({len(retry_response.split())} words)")
            return retry_response
        elif retry_response:
            # Use retry response even if not longer (candidate made effort)
            return retry_response
        else:
            print(" No additional response provided, continuing with original answer.")
    
    # Handle completely empty responses
    if not response:
        print("  No response detected.")
        response = input(" Please provide a response: ").strip()
        if not response:
            return "No response provided"
    
    return response

@tool
def log_conversation(speaker: str, message: str, analysis: str = "") -> str:
    """Log conversation entries with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = f"[{timestamp}] {speaker}: {message}"
    if analysis:
        log_entry += f"\n    Analysis: {analysis}"
    print(log_entry)
    return log_entry

@tool
def get_candidate_input(prompt: str) -> str:
    """Get input from candidate via console"""
    print(f"\n🎤 Interviewer: {prompt}")
    print("-" * 50)
    response = input(" Candidate: ")
    return response

@tool
def update_competency_coverage(competency: str, covered: bool) -> str:
    """Update competency tracking"""
    return f"Updated {competency}: {'✓ Covered' if covered else '✗ Not Covered'}"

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

def get_initial_candidate_input_with_retry(prompt: str) -> str:
    """Get initial candidate input with retry for short responses"""
    print(f"\n🎤 Interviewer: {prompt}")
    print("-" * 50)
    response = input("👤 Candidate: ").strip()
    
    # Check if response is too short (less than 10 words) and not empty
    word_count = len(response.split())
    if word_count < 10 and word_count > 0:
        print(f"  Your response seems quite brief.")
        #print(" Could you please provide more details about your experience? This will help us understand you better.")
        print(f" Same question: {prompt}")
        print("-" * 50)
        retry_response = input("👤 Candidate (please elaborate): ").strip()
        
        # Use retry response if provided and it's longer, otherwise keep original
        if retry_response and len(retry_response.split()) > word_count:
            print(f" Thank you for the additional details ({len(retry_response.split())} words)")
            return retry_response
        elif retry_response:
            # Use retry response even if not longer (candidate made effort)
            return retry_response
        else:
            print("  No additional response provided, continuing with original answer.")
    
    # Handle completely empty responses
    if not response:
        print("  No response detected.")
        response = input(" Please provide a response: ").strip()
        if not response:
            return "No response provided"
    
    return response

@tool
def format_question_output(questions: Dict[str, str], rationale: str) -> str:
    """Format the generated questions for output"""
    output = f"\n📋 Generated Questions:\n"
    output += f"Primary: {questions.get('primary', 'N/A')}\n"
    output += f"Alternative: {questions.get('alternative', 'N/A')}\n"
    output += f"Clarification: {questions.get('clarification', 'N/A')}\n"
    output += f"Rationale: {rationale}\n"
    return output