from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch

load_dotenv()

def word_counter(text):
    return len(text.split())

prompt1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
) 

prompt2 = PromptTemplate(
    template='Summarize the following text \n {text}',
    input_variables=['text']
) 

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task= "text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
    (
        lambda x: (
            print("Condition:", len(x.split()) > 10),
            len(x.split()) > 10
        )[1],
        prompt2 | model | parser,
    ),
    RunnablePassthrough(),
)

final_chain = RunnableSequence(report_gen_chain,branch_chain)

result = final_chain.invoke({'topic':'Russia vs Ukrain'})

print(result)

print("\nWord Count:", len(result.split()))

summary = branch_chain.invoke(result)
print("\nSummary:")
print(summary)