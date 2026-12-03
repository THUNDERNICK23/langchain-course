from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain.chat_models import init_chat_model

load_dotenv()

def main():
    print("Hello from langchain-course!")

    information = """
        Subhas Chandra Bose[d] (23 January 1897 – 18 August 1945) was an Indian anti-colonial nationalist whose defiance of British authority in India made him a hero among many Indians,[h] but his wartime alliances with Nazi Germany and the Empire of Japan left a legacy vexed by authoritarianism,[l] antisemitism,[r] and military failure.[v] The honorific Netaji (Hindustani for "Respected Leader") was first applied to Bose in Germany in early 1942—by the Indian soldiers of the Indische Legion and by the German and Indian officials in the Special Bureau for India in Berlin. It is now used throughout India.[w][26]

    Bose was born into wealth and privilege in a large Bengali family in Orissa during the British Raj. The early recipient of an Anglo-centric education, he was sent after college to England to take the Indian Civil Service examination. He succeeded with distinction in the vital first exam but demurred at taking the routine final exam, citing nationalism to be the higher calling. Returning to India in 1921, Bose joined the nationalist movement led by Mahatma Gandhi and the Indian National Congress. He followed Jawaharlal Nehru to leadership in a group within the Congress which was less keen on constitutional reform and more open to socialism.[x] Bose became Congress president in 1938. After reelection in 1939, differences arose between him and the Congress leaders, including Gandhi, over the future federation of British India and princely states, but also because discomfort had grown among the Congress leadership over Bose's negotiable attitude to non-violence, and his plans for greater powers for himself.[28] After the large majority of the Congress Working Committee members resigned in protest,[29] Bose resigned as president and was eventually ousted from the party.[30][31]

    Bose arrived in Nazi Germany in April 1941, where the leadership offered unexpected but equivocal sympathy for India's independence.[32] German funds were employed to open a Free India Centre in Berlin. A 3,000-strong Free India Legion was recruited from among Indian POWs captured by Erwin Rommel's Afrika Korps to serve under Bose.[33][y] Although peripheral to their main goals, the Germans inconclusively considered a land invasion of India throughout 1941. By the spring of 1942, the German army was mired in Russia and Bose became keen to move to southeast Asia, where Japan had just won quick victories.[35] Adolf Hitler during his only meeting with Bose in late May 1942 agreed to arrange a submarine.[36] During this time, Bose became a father; his wife,[6][z] or companion,[37][aa] Emilie Schenkl, gave birth to a baby girl.[38] Identifying strongly with the Axis powers, Bose boarded a German submarine in February 1943.[39][40] Off Madagascar, he was transferred to a Japanese submarine from which he disembarked in Japanese-held Sumatra in May 1943.[39]

    With Japanese support, Bose revamped the Indian National Army (INA), which comprised Indian prisoners of war of the British Indian Army who had been captured by the Japanese in the Battle of Singapore.[41][42] A Provisional Government of Free India (Azad Hind) was declared on the Japanese-occupied Andaman and Nicobar Islands and was nominally presided over by Bose.[43][2][ab] Although Bose was unusually driven and charismatic, the Japanese considered him to be militarily unskilled,[22] and his soldierly effort was short-lived. In late 1944 and early 1945, the British Indian Army reversed the Japanese attack on India. Almost half of the Japanese forces and fully half of the participating INA contingent were killed.[ac] The remaining INA was driven down the Malay Peninsula and surrendered with the recapture of Singapore. Bose chose to escape to Manchuria to seek a future in the Soviet Union which he believed to have turned anti-British.
    """

    summary_template = """
    Given information {information} of a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    # llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-4-hydrogen")
    llm = ChatOllama(temperature=0, model="gpt-oss:20b")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})

    # model = init_chat_model("google_genai:gemini-3.8-flash")
    # response = model.invoke(input={"information": information})
    # response = model.invoke("Why parrots talk?")
    print(response.content)

if __name__ == "__main__":
    main()