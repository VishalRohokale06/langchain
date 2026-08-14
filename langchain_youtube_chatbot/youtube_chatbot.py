from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings,ChatHuggingFace, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

video_id = "Gfr50f6ZBvo"

try:
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id,languages=["en"])

    text = " ".join(snippet.text for snippet in transcript)
    # print(text)

except TranscriptsDisabled:
    print("No caption available for this video")

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = splitter.create_documents([text])

# print(chunks)


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task= "text-generation",
    temperature=0.2
)

model = ChatHuggingFace(llm=llm)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma.from_documents(chunks,embeddings)

data = vector_store.get()

# print(data)

retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})
# answer = retriever.invoke('Give the shor summary of this song')
# print(answer)

prompt =PromptTemplate(
    template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.
    
        Context : {context}
        Question: {question}
        """,
        input_variables= ['context','question']
)

question = "is the topic of nuclear fusion discussed in the video? if yes then what was disscussed"
retrived_docs = retriever.invoke(question)
# print(retrived_docs)

context_text = "\n\n".join(doc.page_content for doc in retrived_docs)
# print(context_text)

final_prompt = prompt.invoke({"context":context_text, "question":question})
# print(final_prompt)

answer = model.invoke(final_prompt)
# print(answer.content)

def format_docs(retrived_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrived_docs)
    return context_text

parallel_chain = RunnableParallel({
    'context' : retriever | RunnableLambda(format_docs),
    'question' : RunnablePassthrough()
})

# print(parallel_chain.invoke('Who is Demis'))

parser = StrOutputParser()

main_chain = parallel_chain | prompt | model | parser
f_answer = main_chain.invoke('Can you summarize the video')

print(f_answer)