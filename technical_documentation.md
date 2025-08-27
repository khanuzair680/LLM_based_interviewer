### AI Interview System
### Overview:
This AI interview system is designed to take advantage of the advances in generative AI specifically with the advent of agenticAI. This project leverages the power of AI agents to process and analyses the answer. The answer is analyzed and provided as a context to the question generation agent to procide the followup question which is specific and convers the bases well. 

The system comprises of following key technological components:
- CrewAI for agents
- Streamlit for UI
- CrewAI for tool creation
- Ollama

## CrewAI:
The key component in this project was the selection of an agentic platform which is easy to adapt and support multi-agent framework. With Microsoft Autogen, Langchain and CrewAI, all of these suport building multiagent workflows but each has its pros and cons

Langchain is the most widely adopted framework with its widerange of support and providiing autonomy to building great technological application using its framework. It also has a great set of tools to support agentic workflows but the drawback of Langchain is its complexity level and complex multiagent coordination. For this application I was looking for a solution which is easier and faster to implement.

Autogen is another great framework but since it has less structured task management and limited tool integration, I decided against it and choose crewAI. Its a newer framework and it provides the best of both langchain in terms of tool integration and also support building your own tools which in my case I built. It also has a great multi agent coordination. One major drawback of CrewAI was rigid workflow structure and lacks in dynamic conversation capabilities offered by Autogen.

Since the workflow I decided is sequential in nature that is Analyzer agent provide analysis to the answer which is then parsed as a context to the question generation agent which yields the question and then an interview coordinator agent whose task is to take up the question and present it to the candidate

Analyzer agent -> Question generation Agent -> Interview coordinator agent

In this specific case CrewAI was best served to provide a robust solution.

## Streamlit UI:

Since I have a limited exposure to a frontend development it was necessary to choose a platform that can accomplish the result faster and with the state management capabilities is able to provide data persistence capabilities. The decision was between Gradio and StreamlitUI, I choose streamlitUI as it has better components out of the box, its easier to build multistage interview workflows.

There is also a personal bias as I have worked, although limited I d found myself to work faster and better with streamlitUI. 

## Tools:
As talked earlier CrewAI support creation of custom tools but it is important to understand what they are. So tools are structured interfaces that allow LM to interact with external system and crewAI tools are better optimized for multi-agent collaboration. There are agent specific tools and shared tools which are shared between agents. 

This soltuion has the following set of tools:


- `check_response_length()` - Validates response adequacy
- `get_candidate_input_with_retry()` - Console input with retry logic
- `log_conversation()` - Timestamped conversation logging
- `get_candidate_input()` - Basic console input
- `update_competency_coverage()` - Tracks assessment progress
- `assess_response_quality()` - Analyzes response content
- `format_question_output()` - Formats generated questions


Analyzer agent utilizes:
assess_response_quality, update_competency_coverage, log_conversation

Interview coordinator agent utilizes:
present_single_question

Question generation agent utilizes:
format_question_output, log_conversation

## Ollama:
For utlization of local LLM, my choice of LLM is qwen2.5:3b due to system constraint. To use this on device I had to install ollama and through its distribution I download the model. The model is hosted locally and uses the command 

- "Ollama pull qwen2.5:3b" for pulling the model
- "Ollama serve" to host the model

One notable constraint of using this mode is the limited context woindow which in case of multiple agent communication would exceed the 4096 tokens thus have to limit it.

Altough I had no difficulty in setting up ollama using langchain ChatOllama for LLM chat initialtion but with crewAi latest installation I ran into some deployment issues which is then fixed by fixing the environment variable and also had to choose crewAI LLM which worked fine.

### Architectural setup:
As briefly mentioned in the overview section, the system comprises of 3 main agent:

Analyzer agent -> The agent analyzes the response from the candidate and provide analysis for a followup

Question Generation Agent -> The question generation agent takes into account analysis and provides multiple followup question but it is tasked to formulate and address the concerns raised by analyzer agent

Interview coordinator agent -> Extract the followup question and present it to the candidate and records the response of the candidate.

Concisely,

1. **Interview Conductor**: Manages flow and candidate interaction
2. **Response Analyzer**: Evaluates responses for depth and clarity
3. **Question Generator**: Creates adaptive follow-up questions


### Agent Tasks
Factory for creating interview tasks:

- `create_analysis_task()` - Task for analyzing responses
- `create_question_generation_task()` - Task for generating questions
- `create_conductor_task()` - Task for candidate interaction
- `create_sequential_tasks()` - Creates complete task chain


Although I did not use the interview coordinator agent in the streamlit_app as its session management allows the better conversation flow as interview coordinator agent is not a smart agent and doesnt generate much but for the console application I took into account the interview coordinator agent. 


### Application Flow
The application is an end to end Agentic workflow for AI interview. The system starts off by asking the user name and position. 

There is 5 different stages and they have predefined questions for each of them. 

The system asks the predefined question and its response is awaited from the candidate. if the response from the candidate is less than 10 words its classified as insufficient and an explanation is required from the candidate. Once the response is adequate, it is then passed to the Analyzer agent to generate a followup question. The same protocol of insufficient response is followed for the response of the followup question and if the response is less than 10 words twice consecutively for onte question, the stage is skipped and question for next stage is asked.

At the end of the interview, candidate can download the response of all the questions and the respective answers with the logs as a json file.


### Improvements
Since this system is conceived and developed in a limited time, there is a lot of learning that happened along the way and prospective improvements. 
This is an improvement that would be an important one is to keep a context header and pass it with each question. Context header would contain the candidate name, skills, years of experience, this set of metadata would allow to keep in check the question asked and make it better in alignment with the skill of the candidate. This would also ensure that within a limited context window, key information is not lost.
Another improvement would be to build with langchain or any other production based tool or even better with own customized system to have better control over the agents and customized flow of information among the agent would I believe yield better result.

