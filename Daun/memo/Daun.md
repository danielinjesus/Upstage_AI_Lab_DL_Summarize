00_Solar 기본 코드드 41.0327, val 0.17
01 prompt 2개 추가 39.44 val 0.18
        1. #Person2# 부분이 dev.csv(검증) 파일에서는 나오지만 훈련에서는 나오지 않는다.
        2. train은 대화와 요약의 비율이 약 21% (GPT)
        "4. The following tokens should remain unaltered: "
                "#Person1#, #Person2#, #Person3#, #Person4#,  #Person5#, #Person6#, #Person7#, #PhoneNumber#, #Address#, #PassportNumber#."
        "5. Ensure that the summary is approximately 21% of the original dialogue's length while retaining the key information and context."
02 prompt GPT에 요청 (pred gold 비교)
        "3. Following the sample's style of summary, provide a concise summary of the given dialogue. Be sure that the summary is simple but captures the essence of the dialogue.\n\n"
        "4. 대화의 핵심 내용만 요약하세요. 대화의 전체 맥락은 생략하고, 각 인물의 관점, 주요 발언, 행동만 간단히 정리하세요.\n"
        "세부규칙 1) 주요 인물(#Person1#, #Person2#) 중심으로 표현하세요.\n"
        "세부규칙 2) 불필요한 설명과 세부 내용을 생략하세요.\n"
        "세부규칙 3) 대화의 핵심 메시지나 결론만 포함하세요.\n"
        "세부규칙 4) 두 인물의 의견과 관점을 명확히 구분하세요.\n"

dev의 train과 infer 비교
"4. Make sure the summary does not exceed 21% of the original dialogue's length while retaining the key information and context and keywords."

3. Solar는 존댓말, train,dev는 평서문을 쓴다 (~이다, ~한다)
"6. Write in formal language without using slang, abbreviations (such as those used in casual chats or emojis), or informal expressions. Use declarative sentences ending with expressions like "is" or "does" rather than Korean honorific, suitable for business or interview contexts.

- kdt 영상
- 업스테이지 수정 https://console.upstage.ai/api/chat
- solar-prompt https://github.com/UpstageAI/solar-prompt-cookbook
- solar api 코드 이해

- 파인튜닝
- 정규식으로 불용어 제거 (빈칸,)
- 데이터 추가