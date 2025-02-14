from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

channel_id = ""
slack_token = ""

client = WebClient(token=slack_token)

message = "슬랙 알람 테스트 중..."

try:
    response = client.chat_postMessage(
        channel=channel_id,
        text=message
    )
    print(f"메시지 전송 성공: {response['ts']}")
except Exception as e:
    print(f"메시지 전송 실패: {e}")