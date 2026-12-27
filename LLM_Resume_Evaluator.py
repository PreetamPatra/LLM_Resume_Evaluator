import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
import json



load_dotenv()
try:
    my_API_key=os.getenv('GROQ_API_KEY')
except:
    print("API key Error")

client=Groq(api_key=my_API_key)
model='qwen/qwen3.8-27b'



job_description="""
Description
Do you want to solve real customer problems through innovative technology? Do you enjoy working on scalable services in a collaborative team environment? Do you want to see your code directly impact millions of customers worldwide?

At Amazon, we hire the best minds in technology to innovate and build on behalf of our customers. Customer obsession is part of our company DNA, which has made us one of the world's most beloved brands.

Our Software Development Engineers (SDEs) use modern technology to solve complex problems while seeing their work's impact first-hand. The challenges SDEs solve at Amazon are meaningful and influence millions of customers, sellers, and products globally. We seek individuals passionate about creating new products, features, and services while managing ambiguity in an environment where development cycles are measured in weeks, not years.

At Amazon, we believe in ownership at every level. As an SDE-I, you'll own the entire lifecycle of your code - from design through deployment and ongoing operations. This ownership mindset, combined with our commitment to operational excellence, ensures we deliver the highest quality solutions for our customers.

We're looking for curious minds who think big and want to define tomorrow's technology. At Amazon, you'll grow into the high-impact engineer you know you can be, supported by a culture of learning and mentorship. Every day brings exciting new challenges and opportunities for personal growth.
Key job responsibilities
• Collaborate and communicate effectively with experienced cross-disciplinary Amazonians to design, build, and operate innovative products and services that delight our customers, while participating in technical discussions to drive solutions forward.
• Design and develop scalable solutions using cloud-native architectures and microservices in a large distributed computing environment.
• Participate in code reviews and contribute to technical documentation.
• Build and maintain resilient distributed systems that are scalable, fault-tolerant, and cost-effective.
• Leverage and contribute to the development of GenAI and AI-powered tools to enhance development productivity while staying current with emerging technologies.
• Write clean, maintainable code following best practices and design patterns.
• Work in an agile environment practicing CI/CD principles while participating in operational responsibilities including on-call duties.
• Demonstrate operational excellence through monitoring, troubleshooting, and resolving production issues.
Basic Qualifications
- Experience with at least one general-purpose programming language such as Java, Python, C++, C#, Go, Rust, or TypeScript
- Experience with data structure implementation, basic algorithm development, and/or object-oriented design principles
- Currently has, or is in the process of obtaining a bachelor’s degree in Computer Science, Computer Engineering, Data Science, Information Systems, or related STEM fields
- Must be 18 years of age of older
Preferred Qualifications
- Experience from previous technical internship(s) or demonstrated project experience
- Experience with one or more of the following: AI tools for development productivity, Cloud platforms (preferably AWS), Database systems (SQL and NoSQL), Contributing to open-source projects, Version control systems, Debugging and troubleshooting complex systems
- Demonstrated ability to learn and adapt to new technologies quickly
- Basic understanding of software development lifecycle (SDLC)
- Strong problem-solving and analytical skills
- Excellent written and verbal communication skills

"""

class jobdescription(BaseModel):
    role: str | None = None
    key_job_responsibilities: list[str] = []
    basic_qualifications: list[str] = []
    preferred_qualifications: list[str] = []
    required_skills: list[str] = []

jobDesc_schema=jobdescription.model_json_schema()

response_format={
    'type':'json_object'
}


system_prompt=f'''
You are an expert job recommender. You will be given a job description your job is to extract structured information from the describtion in {jobDesc_schema} format.
Don't add any extra information. Stay strict to the {jobDesc_schema} format and response in JSON object output.

IMPORTANT:
Don't invent any information. 
If any information is missing in the job description, leave it as an empty list or string in the output.
Don't return fields like 'salary' or 'benefits' or 'properties' or 'type' etc that are not present in the {jobDesc_schema} format.
'''


user_prompt=f'''
analyse the following job description {job_description} and extract structured information from it in {jobDesc_schema} format.
'''


message_system={'role':'system','content':system_prompt}

message_user={'role':'user','content':user_prompt}

messages=[message_system,message_user]

response=client.chat.completions.create(model=model,messages=messages, response_format=response_format, temperature=0)
json_jobDesc=response.choices[0].message.content
# print(json_jobDesc)

job_data=json.loads(json_jobDesc)

job=jobdescription(**job_data)


class MatchResult(BaseModel):
    score: float
    details: dict

class Experience(BaseModel):
    company_name: str | None = Field(default=None, description="Name of the company")
    job_title: str | None = Field(default=None, description="Title of the job held")
    role: str | None = Field(default=None, description="Role or position held")
    years_of_experience: float | None = Field(default=None, description="Number of years of experience")
    skills: list[str] = Field(default_factory=list, description="List of skills")

class Resume(BaseModel):
    name: str | None = Field(default=None, description="Full name of the candidate")
    email: str | None = Field(default=None, description="Email address of the candidate")
    phone_number: str | None = Field(default=None, description="Phone number of the candidate")
    experiences: list[Experience] = Field(default_factory=list, description="List of work experiences")
    education: list[str] = Field(default_factory=list, description="List of educational qualifications")
    skills: list[str] = Field(default_factory=list, description="List of skills possessed by the candidate")
    projects: list[str] = Field(default_factory=list, description="List of projects undertaken by the candidate")
    certifications: list[str] = Field(default_factory=list, description="List of certifications obtained by the candidate")
    total_years_of_experience: float | None = Field(default=None, description="Total years of professional experience")

score_schema=MatchResult.model_json_schema()
resume_schema=Resume.model_json_schema()


def parse_resume(resume_text:str):
    
    system_prompt=f'''
    You are an expert resume parser.
    You will be given a resume your job is to extract structured information from the resume in {resume_schema} format.
    Don't add any extra information. Stay strict to the {resume_schema} format and response in JSON object output.

    IMPORTANT:
    Don't invent any information. 
    If any information is missing in the resume, leave it as an empty list or string in the output.
    Information of skills will also be extracted from experiences, certifications, and projects sections of the resume.
    Information of total_years_of_experience will be calculated as cumulative sum of years of each job_title from experiences section of the resume.
    Information of experiences may also be there with titles work experience, professional experience, employment history, etc. So please extract experiences from all such sections.
    Keep the text concise and easy readable don't invent and add extra information don't use unnecassary tokens.
    '''
    
    user_prompt=f'''
    analyse the following resume {resume_text} and extract structured information from it in {resume_schema} format.
    '''
    
    message_system={'role':'system','content':system_prompt}
    
    message_user={'role':'user','content':user_prompt}
    
    messages=[message_system,message_user]
    
    response=client.chat.completions.create(model=model,messages=messages, response_format=response_format, temperature=0)
    json_resume=response.choices[0].message.content
    
    resume_data=json.loads(json_resume)
    
    parsed_resume=Resume(**resume_data)
    
    return parsed_resume


def evaluate_resume(parsed_resume, job) -> MatchResult: 
    
    system_prompt=f'''
    You are an expert resume evaluator.
    You will be given a parsed resume {parsed_resume.model_dump_json()} and a job description {job.model_dump_json()} your job is to evaluate the resume against the job description and provide a match score between 0 to 100 and short and useful explanation of the score in {score_schema} format.
    Don't add any extra information. Stay strict to the {score_schema} format.

    Give me:

    Inside score provide the following information:
    1. score: A match score between 0 to 100 indicating how well the resume matches the job description.

    Inside details provide the following information:
    1. candidate's name
    2. candidate's matching skills
    3. candidate's missing skills
    4. candidate's matching experiences
    5. candidate's missing experiences
    6. A short and useful verdict of the score

    IMPORTANT:
    Don't invent any information. 
    Keep the text concise and easy readable don't invent and add extra information don't use unnecassary tokens.
    '''
    
    user_prompt=f'''
    analyse the following parsed resume {parsed_resume.model_dump_json()} and job description {job.model_dump_json()} and evaluate the score in {score_schema} format.
    '''
    
    message_system={'role':'system','content':system_prompt}
    
    message_user={'role':'user','content':user_prompt}
    
    messages=[message_system,message_user]
    
    response=client.chat.completions.create(model=model,messages=messages, response_format=response_format, temperature=0)
    json_match_result=response.choices[0].message.content
    
    match_result_data=json.loads(json_match_result)
    
    match_result=MatchResult(**match_result_data)
    
    return match_result


