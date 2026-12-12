"""A small help-center corpus and one question per article.

Six topics with four articles each, so neighbours inside a topic are close
and a wrong embedding can swap which article ranks first.
"""

DOCS = {
    "refund-policy": "Refunds are issued to the original payment method within 30 days of purchase.",
    "refund-gift-cards": "Gift cards can be refunded within 7 days if the balance has not been used.",
    "refund-subscriptions": "Annual subscriptions are refunded pro rata when cancelled in the first month.",
    "refund-damaged": "Items that arrive damaged are refunded in full once you send a photo.",
    "ship-times": "Standard shipping takes 3 to 5 business days inside the country.",
    "ship-international": "International orders ship by air and usually arrive within 10 days.",
    "ship-tracking": "A tracking number is emailed as soon as the parcel leaves the warehouse.",
    "ship-address": "You can change the delivery address until the order is packed.",
    "acct-password": "Reset your password from the sign-in page using the forgot password link.",
    "acct-2fa": "Turn on two-factor authentication in security settings with an authenticator app.",
    "acct-email": "Change the email on your account under profile, then confirm the new address.",
    "acct-delete": "Deleting your account removes order history and cannot be undone.",
    "pay-cards": "We accept Visa, Mastercard and American Express credit and debit cards.",
    "pay-declined": "A declined card usually means the bank blocked the charge or the address did not match.",
    "pay-invoice": "Business customers can pay by invoice with 30-day terms after approval.",
    "pay-currency": "Prices are charged in your local currency and your bank sets the exchange rate.",
    "plan-upgrade": "Upgrading your plan takes effect at once and you pay the difference for this cycle.",
    "plan-downgrade": "Downgrades take effect at the end of the current billing period.",
    "plan-trial": "The free trial lasts 14 days and needs no card to start.",
    "plan-seats": "Team plans let an admin add or remove seats at any time.",
    "data-export": "Export all your data as a CSV file from the account settings page.",
    "data-retention": "Deleted projects are kept for 30 days before they are erased for good.",
    "data-location": "Customer data is stored in the region chosen when the workspace was created.",
    "data-backup": "Workspaces are backed up every night and backups are kept for two weeks.",
}

QUERIES = [
    ("How long do I have to get my money back?", "refund-policy"),
    ("Can I return an unused gift card?", "refund-gift-cards"),
    ("I cancelled my yearly plan after two weeks, do I get money back?", "refund-subscriptions"),
    ("My package came broken, what do I do?", "refund-damaged"),
    ("How many days until my order arrives?", "ship-times"),
    ("Do you deliver overseas?", "ship-international"),
    ("Where is my parcel right now?", "ship-tracking"),
    ("I moved, can I send the order somewhere else?", "ship-address"),
    ("I forgot my password", "acct-password"),
    ("How do I set up an authenticator code when logging in?", "acct-2fa"),
    ("I want to use a different email address on my profile", "acct-email"),
    ("Close my account permanently", "acct-delete"),
    ("Which credit cards can I use?", "pay-cards"),
    ("Why was my card rejected?", "pay-declined"),
    ("Can my company pay later with an invoice?", "pay-invoice"),
    ("What currency will I be charged in?", "pay-currency"),
    ("What happens to billing when I move to a bigger plan?", "plan-upgrade"),
    ("When does switching to a cheaper plan start?", "plan-downgrade"),
    ("Is there a free trial and do I need a card?", "plan-trial"),
    ("How do I add more users to my team?", "plan-seats"),
    ("Download a spreadsheet of everything I have", "data-export"),
    ("Can I recover a project I deleted last week?", "data-retention"),
    ("In which country is my data kept?", "data-location"),
    ("How often do you back up my workspace?", "data-backup"),
]
