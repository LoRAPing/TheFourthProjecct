from collections import deque
from collections.abc import Callable, Sequence

from kant4.model_client.transports.token_count import count_whitespace_tokens
from kant4.model_client.transports.types import ChatReply, ChatRequest
from kant4.shared_model.errors import InvalidInputError, ModelCallError

ECHO_REPLY_PREFIX = "[가짜 응답] "

ChatReplyRule = Callable[[ChatRequest], ChatReply]


def build_echo_reply(request: ChatRequest) -> ChatReply:
    last_content = request.messages[-1].content if request.messages else ""
    reply_text = f"{ECHO_REPLY_PREFIX}{last_content}"
    return ChatReply(
        text=reply_text,
        finish_reason="stop",
        input_tokens=sum(
            count_whitespace_tokens(message.content) for message in request.messages
        ),
        output_tokens=count_whitespace_tokens(reply_text),
    )


class FakeChatTransport:
    def __init__(
        self,
        replies: Sequence[ChatReply] = (),
        reply_rule: ChatReplyRule | None = None,
    ) -> None:
        if replies and reply_rule is not None:
            raise InvalidInputError("응답 목록과 응답 규칙을 함께 줄 수 없다")
        self._pending_replies = deque(replies)
        self._reply_rule = reply_rule
        self.received_requests: list[ChatRequest] = []

    async def send_chat_request(self, request: ChatRequest) -> ChatReply:
        self.received_requests.append(request)
        if self._reply_rule is not None:
            return self._reply_rule(request)
        if not self._pending_replies:
            raise ModelCallError("가짜 대화 전달 방식에 남은 응답이 없다")
        return self._pending_replies.popleft()
