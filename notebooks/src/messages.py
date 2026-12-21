from typing import Any

import base64

from langchain.messages import HumanMessage

class MultiModalHumanMessage:

    def __init__(self, content: str | list[str | dict[Any, Any]] = []):
        if isinstance(content, str):
            self.content = [content]
        
        self.content = content

    @property
    def message(self):
        return HumanMessage(content=self.content)

    def upload_image(self, img_bytes: bytes):

        # Now base64 encode
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        content = {"type": "image", "base64": img_b64, "mime_type": "image/png"}

        self.content.append(content)

    def upload_text(self, text: str):

        self.content.append({"type": "text", "text": text})
