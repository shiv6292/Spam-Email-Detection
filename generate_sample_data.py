"""Generate a synthetic spam/ham email dataset (emails.csv) for demo purposes.

This is TEMPLATE-BASED data, so models score unrealistically well on it.
For real results, train on a real corpus (see README.md) using the same
two-column CSV format: label (spam/ham), text.
"""
import argparse
import random

import pandas as pd

SPAM_SUBJECTS = [
    "URGENT: Your account has been suspended",
    "You have won a {prize}!!!",
    "Claim your FREE {prize} now",
    "Limited time offer - {discount}% OFF",
    "Make ${amount} a day working from home",
    "Congratulations! You've been selected",
    "Act now: final notice about your {thing}",
    "Cheap meds online - no prescription needed",
    "Lowest mortgage rates guaranteed",
    "Verify your {thing} immediately",
]
SPAM_BODIES = [
    "Dear customer, click here {link} to claim your {prize}. This offer expires in 24 hours. Reply with your bank details to receive ${amount}.",
    "WINNER!! You have been selected to receive a free {prize}. Call now or visit {link}. No purchase necessary. Act fast, limited supply!",
    "Your {thing} has been locked. Confirm your password and credit card number at {link} to avoid permanent closure.",
    "Earn ${amount} per week from home with no experience. Send a small registration fee today. Guaranteed income, risk free!",
    "Buy now and save {discount}% on all products. Click {link} for exclusive deals. Unsubscribe at the bottom. Don't miss out!!!",
    "I am a prince and need your help transferring ${amount}. You will receive 30% commission. Send your account number to proceed.",
    "Hot singles in your area want to meet you. Click {link} now. 100% free sign up. Over 18 only.",
    "Increase your income now! Work from home, be your own boss. Click {link}. Cash bonus of ${amount} for new members.",
]
HAM_SUBJECTS = [
    "Meeting notes from {day}",
    "Re: project timeline",
    "Lunch on {day}?",
    "Quarterly report draft attached",
    "Question about the {topic} assignment",
    "Invoice #{num} for your records",
    "Team standup moved to {time}",
    "Photos from the weekend",
    "Re: {topic} code review",
    "Reminder: dentist appointment {day}",
]
HAM_BODIES = [
    "Hi team, attaching the notes from our {topic} discussion. Please review and send me any corrections before {day}.",
    "Hey, are you free for lunch on {day}? There's a new place near the office I wanted to try. Let me know what works.",
    "Thanks for sending the draft. I made a few comments on the {topic} section. Can we go over them at {time}?",
    "Just a reminder that the standup is moved to {time} tomorrow. Bring your updates on the {topic} work.",
    "Hi, I've fixed the bug in the {topic} module and opened a pull request. Could you take a look when you have a moment?",
    "Please find the invoice #{num} attached. Payment is due by the end of the month. Let me know if you have questions.",
    "It was great seeing everyone this weekend! I've uploaded the photos to the shared folder. Talk soon.",
    "Can you send me the slides from yesterday's {topic} lecture? I missed the last part and want to catch up before {day}.",
]

PRIZES = ["iPhone", "gift card", "cruise vacation", "cash prize", "laptop", "luxury watch"]
THINGS = ["bank account", "PayPal account", "email account", "invoice", "package delivery"]
LINKS = ["http://bit.ly/x7Kd2", "www.claim-prize-now.biz", "http://secure-login.verify-acct.info", "http://cheap-deals.top/offer"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TOPICS = ["machine learning", "database", "marketing", "budget", "design", "networking", "statistics"]
TIMES = ["9:30", "10am", "2pm", "3:15pm", "11:00"]


def fill(template, rng):
    return template.format(
        prize=rng.choice(PRIZES),
        thing=rng.choice(THINGS),
        link=rng.choice(LINKS),
        discount=rng.choice([30, 50, 70, 90]),
        amount=rng.choice([500, 1000, 5000, 25000, 100000]),
        day=rng.choice(DAYS),
        topic=rng.choice(TOPICS),
        time=rng.choice(TIMES),
        num=rng.randint(1000, 9999),
    )


def make_email(label, rng, noise):
    subjects, bodies = (SPAM_SUBJECTS, SPAM_BODIES) if label == "spam" else (HAM_SUBJECTS, HAM_BODIES)
    subject, body = fill(rng.choice(subjects), rng), fill(rng.choice(bodies), rng)
    # Label noise / overlap: sometimes mix in text from the other class so the
    # task is not perfectly separable.
    if rng.random() < noise:
        other_bodies = HAM_BODIES if label == "spam" else SPAM_BODIES
        body += " " + fill(rng.choice(other_bodies), rng)
    return f"Subject: {subject}\n\n{body}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3000, help="total emails")
    p.add_argument("--spam-ratio", type=float, default=0.35)
    p.add_argument("--noise", type=float, default=0.25, help="share of emails with mixed-in other-class text")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="emails.csv")
    args = p.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for _ in range(args.n):
        label = "spam" if rng.random() < args.spam_ratio else "ham"
        rows.append({"label": label, "text": make_email(label, rng, args.noise)})
    df = pd.DataFrame(rows).drop_duplicates(subset="text").sample(frac=1, random_state=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} emails to {args.out}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
