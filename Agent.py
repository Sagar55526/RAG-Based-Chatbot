from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain import hub
from dotenv import load_dotenv
import os

# Load environment variables from .env
load_dotenv()

# Get API key from environment
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
wikipedia_content_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

loader = WebBaseLoader("https://docs.python.org/3/howto/logging.html")
logging_content = loader.load()
document = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(logging_content)

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY,
)

vectordb = FAISS.from_documents(document, embeddings)
retriever = vectordb.as_retriever()

langsmith_retriever_tool = create_retriever_tool(
    retriever, "logging_search", "Search for logging methodologies asked by user"
)

arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv_content_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

tools = [wikipedia_content_tool, arxiv_content_tool, langsmith_retriever_tool]

prompt = hub.pull("hwchase17/openai-tools-agent")

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print(agent_executor.invoke({"input": "What is logging in python ?"}))
