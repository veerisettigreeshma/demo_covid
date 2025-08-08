import google.generativeai as genai

genai.configure(api_key="AIzaSyAxDkMEYnHKywuGsn1ufw_H7qn6uzQt-Z0")

model = genai.GenerativeModel(model_name="gemini-2.0-flash")
chat = model.start_chat(history=[])

while True:
    prmt = input("You: ").strip()
    if prmt.lower() == "exit":
        break

    if not prmt:
        print("Please enter a non-empty prompt.")
        continue

    res = chat.send_message(prmt)
    print("Bot:", res.text)
