"""What the car says. Short, one instruction each, because a drowsy driver will not parse a paragraph."""
SAY = {
    "en": {
        "away": "Eyes on the road.",
        "distracted": "Look up. Eyes on the road, now.",
        "phone": "Put the phone down.",
        "tired": "You're getting tired. Let's plan a stop.",
        "drowsy": "You're too tired to drive safely. Stop at the next safe place and nap for fifteen minutes.",
        "microsleep": "Wake up! You just fell asleep.",
        "asleep": "Wake up! Wake up! Brake gently.",
        "unresponsive": "Look up, or press the wheel button. The car will stop in five seconds.",
        "takeover": "No response. Slowing down and stopping the car.",
        "unseen": "I can't see your face. Please check the camera.",
        "eyes_hidden": "I can't see your eyes, so I'm watching your head only.",
        "tense": "Tough traffic. Breathe in slowly, and out for longer.",
        "nap_over": "Fifteen minutes. Time to wake up. Walk around before you drive.",
    },
    "hi": {
        "away": "सड़क पर ध्यान दीजिए।",
        "distracted": "ऊपर देखिए। नज़र सड़क पर रखिए।",
        "phone": "फ़ोन नीचे रख दीजिए।",
        "tired": "आप थक रहे हैं। थोड़ी देर में रुकते हैं।",
        "drowsy": "आप बहुत थके हुए हैं। अगली सुरक्षित जगह पर रुकिए और पंद्रह मिनट की झपकी लीजिए।",
        "microsleep": "उठिए! आपकी आँख लग गई थी।",
        "asleep": "उठिए! उठिए! धीरे से ब्रेक लगाइए।",
        "unresponsive": "ऊपर देखिए या स्टीयरिंग का बटन दबाइए। गाड़ी पाँच सेकंड में रुकेगी।",
        "takeover": "कोई जवाब नहीं मिला। गाड़ी धीरे करके रोक रहे हैं।",
        "unseen": "आपका चेहरा नहीं दिख रहा। कैमरा देख लीजिए।",
        "eyes_hidden": "आपकी आँखें नहीं दिख रहीं, इसलिए सिर्फ़ सिर पर नज़र है।",
        "tense": "ट्रैफ़िक मुश्किल है। धीरे साँस लीजिए, और उससे भी धीरे छोड़िए।",
        "nap_over": "पंद्रह मिनट हो गए। उठ जाइए। गाड़ी चलाने से पहले थोड़ा टहल लीजिए।",
    },
}

HEADLINE = {
    "attentive": "Clear road ahead", "parked": "Parked", "calibrating": "Getting to know you",
    "eyes_hidden": "Eyes hidden", "tense": "Easy does it", "away": "Eyes on the road",
    "tired": "Plan a stop", "distracted": "Look up", "phone": "Put the phone down",
    "drowsy": "Stop and rest", "unseen": "Can't see you", "microsleep": "Wake up",
    "asleep": "Wake up", "unresponsive": "Respond now", "takeover": "Stopping the car",
}
