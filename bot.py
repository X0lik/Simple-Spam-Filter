import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from spam_filter import NaiveBayesSpamFilter
load_dotenv()

class SpamDetectionBot:
    def __init__(self, token: str, spam_filter: NaiveBayesSpamFilter):
        """
        Initialize Telegram bot with spam filter.

        Args:
            token: Telegram bot token
            spam_filter: Trained spam filter model
        """
        self.token = token
        self.spam_filter = spam_filter
        self.application = Application.builder().token(token).build()

        # Register handlers
        self._register_handlers()

    def _register_handlers(self):
        """Register bot command and message handlers"""
        self.application.add_handler(CommandHandler("start", self.start_command))
        self.application.add_handler(CommandHandler("help", self.help_command))
        self.application.add_handler(CommandHandler("stats", self.stats_command))
        self.application.add_handler(CommandHandler("words", self.words_command))
        self.application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        welcome_text = (
            "<b>✅ Spam Filter активен</b>\n\n"
            "Отправьте мне любой текст, и я проанализирую его.\n\n"
            "<b>Доступные команды:</b>\n"
            "|  /start - Показать это сообщение\n"
            "|  /help - Показать справку\n"
            "|  /stats - Показать статистику модели\n"
            "|  /info_words - Показать наиболее информативные слова"
        )
        await update.message.reply_text(welcome_text, parse_mode='HTML')

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        help_text = (
            "<b>📝 Справка по использованию:</b>\n\n"
            "1. Отправьте текстовое сообщение боту\n"
            "2. Бот проанализирует текст и определит вероятность спама\n"
            "3. Результат будет показан с вероятностью и решением\n\n"
            "<b>Команды:</b>\n"
            "/start - Приветственное сообщение\n"
            "/help - Показать эту справку\n"
            "/stats - Статистика обучения модели\n"
            "/words - Топ-10 наиболее информативных слов"
        )
        await update.message.reply_text(help_text, parse_mode='HTML')

    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        total_emails = self.spam_filter.spam_count + self.spam_filter.ham_count

        stats_text = (
            "<b>💻 Статистика модели:</b>\n\n"
            f"— Всего обучено: {total_emails} писем\n"
            f"— Спам: {self.spam_filter.spam_count} писем\n"
            f"— Не спам: {self.spam_filter.ham_count} писем\n"
            f"— Размер словаря: {len(self.spam_filter.vocabulary)} слов\n"
            f"— Параметр сглаживания: {self.spam_filter.alpha}"
        )
        await update.message.reply_text(stats_text, parse_mode='HTML')

    async def words_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        informative_words = self.spam_filter.get_most_informative_words(10)

        if not informative_words:
            await update.message.reply_text("Нет данных об информативных словах.")
            return

        response = "<b>🔝 Топ-10 наиболее информативных слов:</b>\n\n"
        for i, (word, ratio) in enumerate(informative_words, 1):
            p_spam = self.spam_filter.word_prob_spam(word)
            p_ham = self.spam_filter.word_prob_ham(word)
            response += f"{i}. <b>{word}</b>\n"
            response += f"   Отношение: {ratio:.2f}\n"
            response += f"   P(спам)={p_spam:.4f}, P(не спам)={p_ham:.4f}\n\n"

        if len(response) > 4096:
            response = response[:4093] + "..."

        await update.message.reply_text(response, parse_mode='HTML')

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message_text = update.message.text

        await update.message.chat.send_action(action="typing")

        probability = self.spam_filter.predict_proba(message_text)
        prediction = self.spam_filter.predict(message_text)

        if prediction == 1:
            verdict = "❌ Обнаружен спам"
        else:
            verdict = "✅ Спам не выявлен"

        prob_percent = probability * 100

        response = (
            f"<b>{verdict}</b>\n\n"
            f"• <b>Вероятность спама:</b> {self._get_confidence_level(probability)} ({prob_percent:.1f}%)\n"
        )

        await update.message.reply_text(response, parse_mode='HTML')

    def _get_confidence_level(self, probability: float) -> str:
        if probability >= 0.9:
            return "Очень высокая"
        elif probability >= 0.7:
            return "Высокая"
        elif probability >= 0.4:
            return "Средняя"
        elif probability >= 0.2:
            return "Низкая"
        else:
            return "Очень низкая"

    def run(self):
        print("⚠️ Bot loading..")
        print("Press Ctrl+C to stop")
        self.application.run_polling(allowed_updates=Update.ALL_TYPES)


def train_default_filter() -> NaiveBayesSpamFilter:
    emails = [
        # Spam examples
        "Заработай миллион за день, перейди по ссылке",
        "Акция! Только сегодня бесплатно",
        "Вы выиграли приз! Заберите здесь",
        "Увеличь свой доход, работая из дома",
        "Срочно! Бесплатные деньги по ссылке",
        "Заработай быстро, переходя по ссылке",

        # Non-spam examples (non-spam)
        "Привет, как дела? Завтра встреча в 10:00",
        "Отчет по проекту за апрель прилагается",
        "Напоминание о оплате счета №123",
        "Доброе утро! Пожалуйста, проверьте вложения",
        "Расписание конференции на следующей неделе",
        "Завтра встреча в 11:00 у офиса",
        "Отчет за май готов, смотри в приложении"
    ]

    labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    spam_filter = NaiveBayesSpamFilter(alpha=1.0)
    spam_filter.train(emails, labels)

    print("✅ Spam filter trained successfully")
    return spam_filter


def run_bot():
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""

    if not token or token == "":
        print("❌ Error: TELEGRAM_BOT_TOKEN not set or has default value!")
        return

    spam_filter = train_default_filter()
    bot = SpamDetectionBot(token, spam_filter)
    bot.run()


if __name__ == "__main__":
    run_bot()