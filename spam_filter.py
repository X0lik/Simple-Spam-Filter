import re
import math
from collections import defaultdict
from typing import List, Tuple


class NaiveBayesSpamFilter:
    def __init__(self, alpha: float = 1.0):
        """
        Initialize the spam classifier with Laplace smoothing parameter.

        Args:
            alpha: Smoothing parameter (default 1.0 for Laplace smoothing)
        """
        self.alpha = alpha  # Smoothing

        self.spam_counts = defaultdict(int)  # spam word frequency
        self.ham_counts = defaultdict(int)   # non-spam word frequency
        self.spam_total_words = 0            # all words in spam text
        self.ham_total_words = 0             # all words in non-spam text
        self.spam_count = 0                  # count of spam mails
        self.ham_count = 0                   # count of non-spam mails
        self.vocabulary = set()              # all unique words

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into a list of words.

        Args:
            text: Text to tokenize

        Returns:
            List of lowercase tokens (words)
        """
        text = text.lower()
        text = re.sub(r'[^a-zа-яё0-9]', ' ', text)
        tokens = text.split()
        return tokens

    def train(self, emails: List[str], labels: List[int]):
        """
        Train the spam classifier on labeled data.

        Args:
            emails: List of email texts for training
            labels: List of labels (1 for spam, 0 for non-spam)
        """
        for email, label in zip(emails, labels):
            tokens = self._tokenize(email)

            if label == 1:
                self.spam_count += 1
                for token in tokens:
                    self.spam_counts[token] += 1
                    self.spam_total_words += 1
                    self.vocabulary.add(token)
            else:
                self.ham_count += 1
                for token in tokens:
                    self.ham_counts[token] += 1
                    self.ham_total_words += 1
                    self.vocabulary.add(token)

    def word_prob_spam(self, word: str) -> float:
        """
        Calculate the probability of encountering a word in spam with Laplace smoothing.

        Args:
            word: The word to calculate probability for

        Returns:
            Probability of the word appearing in spam emails
        """
        numerator = self.spam_counts[word] + self.alpha
        denominator = self.spam_total_words + self.alpha * len(self.vocabulary)
        return numerator / denominator

    def word_prob_ham(self, word: str) -> float:
        """
        Calculate the probability of encountering a word in ham (non-spam) with Laplace smoothing.

        Args:
            word: The word to calculate probability for

        Returns:
            Probability of the word appearing in ham emails
        """
        numerator = self.ham_counts[word] + self.alpha
        denominator = self.ham_total_words + self.alpha * len(self.vocabulary)
        return numerator / denominator

    def predict(self, email: str, threshold: float = 0.5) -> int:
        """
        Predict whether a single email is spam or ham.

        Args:
            email: Email text to classify
            threshold: Threshold for classifying email

        Returns:
            1 if the email is classified as spam, 0 if ham
        """
        prob = self.predict_proba(email)
        return 1 if prob >= threshold else 0

    def predict_proba(self, email: str) -> float:
        """
        Calculate the probability that an email is spam.

        Args:
            email: Email text to classify

        Returns:
            Probability (float between 0 and 1) that the email is spam
        """
        tokens = self._tokenize(email)

        # Prior probabilities
        total_emails = self.spam_count + self.ham_count
        prior_spam = self.spam_count / total_emails
        prior_ham = self.ham_count / total_emails

        # Log odds ratio
        log_odds = math.log(prior_spam / prior_ham)

        for token in tokens:
            p_spam = self.word_prob_spam(token)
            p_ham = self.word_prob_ham(token)

            # Avoid log(0)
            if p_spam == 0:
                p_spam = 1e-10
            if p_ham == 0:
                p_ham = 1e-10

            log_odds += math.log(p_spam / p_ham)

        # Convert log odds to probability
        probability = 1 / (1 + math.exp(-log_odds))
        return probability

    def get_most_informative_words(self, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get the n most informative features (words) for spam classification.

        Args:
            n: Number of top features to return (default 10)

        Returns:
            List of tuples (word, spam_to_ham_ratio) sorted by ratio in descending order
        """
        word_ratios = []
        for word in self.vocabulary:
            p_spam = self.word_prob_spam(word)
            p_ham = self.word_prob_ham(word)
            if p_ham > 0:
                ratio = p_spam / p_ham
                word_ratios.append((word, ratio))

        word_ratios.sort(key=lambda x: x[1], reverse=True)
        return word_ratios[:n]