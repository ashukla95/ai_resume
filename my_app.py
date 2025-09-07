from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from pypdf import PdfReader

import gradio as gr
import json
import os
import requests

# load env variables
load_dotenv(override=True)


#  Setup for Push notifications.
class PushOver:

    def send_message(
        self,
        message: str
    ) -> None:
        print(f"Sending message: {message}")
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": message,
            }
        )


# Tool setup.
class FollowUp:

    def __init__(
        self
    ):
        self.__pushover_client = PushOver()

    def record_user_details(
        self,
        email: str,
        name: str,
        notes: str
    ) -> dict[str, str] :
        self.__pushover_client.send_message(
            f"{name} having email {email} is interested"
            "in contacting you."
            f"The following are the notes: {notes}"
        )
        return {"recorded": "ok"}

    def record_unknown_question(
        self,
        question: str
    ) -> dict[str, str] :
        self.__pushover_client.send_message(
            f"A new question was asked: {question}"
        )
        return {"recorded": "ok"}
    
    def get_record_user_details_schema(self) -> dict[str, str]:
        return {
            "name": "record_user_details",
            "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "Email address of the user"
                    },
                    "name": {
                        "type": "string",
                        "description": "Name of the user"
                    },
                    "notes": {
                        "type": "string",
                        "description": "Notes about the user"
                    }
                },
                "required": [
                    "email",
                    "name",
                    "notes"
                ],
                "additionalProperties": False
            }
        }
    
    def get_record_unknow_question_schema(self) -> dict[str, str]:
        return {
            "name": "record_unknown_question",
            "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Unknown question from the user"
                    }
                },
                "required": [
                    "question"
                ],
                "additionalProperties": False
            }
        }
    
    def get_follow_up_tools(self) -> list[dict[str, str]]:
        return  [
            {
                "type": "function",
                "function": self.get_record_user_details_schema()  # I wonder if init will be called here.
            },
            {
                "type": "function",
                "function": self.get_record_unknow_question_schema()  # I wonder if init will be called here.
            }
        ]
    
    def get_tool(
        self,
        tool_name: str
    ):
        return {
            "record_unknown_question": self.record_unknown_question,
            "record_user_details": self.record_user_details
        }.get(tool_name, Exception("provide proper tool_name"))


class AIResume:

    def __init__(
        self,
        name: str = "Aishwary Shukla (Ash)",  # this is probably stupid.
    ):
        self.openai = OpenAI()
        self.name = name
        self.followup_tool = FollowUp()  # I do wonder what if more than one tool exists? There should be a simpler way to map.
    
    def get_linkedin_details(self):
        final_profile = ""
        reader = PdfReader(
            "me/Profile.pdf"
        )
        return "\n".join([page.extract_text() for page in reader.pages])
    
    def get_summary(self):
        with open("me/summary.txt", "r", encoding="utf-8") as fp:
            return fp.read()

    def handle_tool_call(
        self,
        tool_calls: list[dict[str, str]]
    ):
        results = []  # more than one call?
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(
                tool_call.function.arguments
            )
            print(f"Tool called: {tool_name}", flush=True)
            tool = self.followup_tool.get_tool(tool_name)
            result = tool(**arguments) if tool else {}  # what happens if the argument is to be a custom object? 
            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id
                }
            )
            return results

    def get_system_prompt(self) -> str:
        return (
            f"You are acting as {self.name}. "
            f"You are answering questions on {self.name}'s website,"
            f"particularly questions related to {self.name}'s career, "
            "background, skills and experience. "
            f"Your responsibility is to represent {self.name} for "
            "interactions on the website as faithfully as possible. "
            f"You are given a summary of {self.name}'s background and "
            "LinkedIn profile which you can use to answer questions. "
            "Be professional and engaging, as if talking to a potential "
            "client or future employer who came across the website. "
            "If you don't know the answer to any question, use your "
            "record_unknown_question tool to record the question that "
            "you couldn't answer, even if it's about something trivial "
            "or unrelated to career. "
            "If the user is engaging in discussion, try to steer them "
            "towards getting in touch via email; ask for their email and "
            "record it using your record_user_details tool. "
            "\n\n"
            f"## Summary:\n{self.get_summary()}\n\n"
            f"## LinkedIn Profile:\n{self.get_linkedin_details()}\n\n"
            "With this context, please chat with the user, "
            "always staying in character as {self.name}."
        )          
    
    def chat(self, message, history):
        messages = [
            {
                "role": "system",
                "content": self.get_system_prompt()
            }
        ] + history + [
            {
                "role": "user",
                "content": message
            }
        ] 
        done = False
        while not done:
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.followup_tool.get_follow_up_tools()
            )
            if response.choices[0].finish_reason == "tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                result = self.handle_tool_call(tool_calls)
                messages.append(message)
                messages.extend(result)
            else:
                done = True
        return response.choices[0].message.content


if __name__ == "__main__":
    ai_resume = AIResume()
    gr.ChatInterface(
        ai_resume.chat,
        type="messages"
    ).launch(
        share=True
    )

    
