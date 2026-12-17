from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from graph.schemas import QueryOutput, SummaryOutput, CompletionOutput

load_dotenv()  # Load environment variables from .env file

# defining the llm to generate queries from the topic and the summary till now
llm1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.8)

llm1_with_structured_output = llm1.with_structured_output(QueryOutput)

# defining the 2nd llm to generate summary from the results of the queries
llm2 = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

llm2_with_structured_output = llm2.with_structured_output(SummaryOutput)

# defining a 3rd llm to determine if the research process is complete based on the summary and results
llm3 = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

llm3_with_structured_output = llm3.with_structured_output(CompletionOutput)
