# Simple Spam-Filter
This is a simple spam filter based on Bayes Theorem  
It detects spam messages through learning on it's own base  
Precision depends on count of mail examples with setted spam and non-spam mails (so you can make it better)  

# Introduction
This algorithm calculating each word independently from others  
If probability are equal or higher than 0.5 - algorithm marks mail as a spam  
Difficulty of bypassing this filter depends on which mail examples you're using  

# For developers
This filter can be easily integrated and configured because of this features:  
+ All logic written as separate module (spam_filter.py)
+ All functions has comments for Python Linter (for example, mypy)
+ Default precision based on your own database for learning
+ Due to returning spam probability, you can decide what to do with this current mail
+ Precision can be configured
