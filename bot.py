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
        # Spam examples (1)
        "Заработай миллион за день, перейди по ссылке",
        "Акция! Только сегодня бесплатно",
        "Вы выиграли приз! Заберите здесь",
        "Увеличь свой доход, работая из дома",
        "Срочно! Бесплатные деньги по ссылке",
        "Заработай быстро, переходя по ссылке",
        "Купите чудо-таблетки для похудения сейчас",
        "Вам одобрен кредит до 1 млн рублей",
        "Инвестируй в крипту и стань богатым за ночь",
        "Последний день скидка 90% на курс",
        "Разблокируй доступ к супер предложению",
        "Лучший способ заработать на дому",
        "Ваш аккаунт заблокирован, подтвердите вход по ссылке",
        "Получи iPhone 15 бесплатно, пройди опрос",
        "Заработок от 5000 рублей в день без опыта",
        "Уникальная возможность купить квартиру за 1 рубль",
        "Вы стали миллиардером, заберите выигрыш",
        "Быстрый займ на карту без проверок",
        "Ваша посылка ждет подтверждения по ссылке",
        "Розыгрыш 10 миллионов, участвуй сейчас",
        "Бесплатный мастер-класс по успешному успеху",
        "Турция за копейки, только сегодня",
        "Продажа баз данных клиентов, доступно 1000+ контактов",
        "Секретная формула богатства от Тинькофф",
        "Налоговая задолженность, проверьте по ссылке",
        "Ваш номер выиграл в лотерее, заберите приз",
        "Дипломы, права, сертификаты без обучения",
        "Скидка 95% на товары для дома, пока не ушло",
        "Предложение для избранных, перейдите по ссылке",
        "Доход 100% за 1 день, гарантия возврата",
        "Нужен мужчина для встречи, напиши мне",
        "Элитные проститутки вашего города",
        "Удвоим депозит за 2 часа, заходите",
        "Работа на дому для мам в декрете, 2000$/день",
        "Списки олигархов для инвестиций, скачай здесь",
        "Ваш пароль взломан, чтобы восстановить перейдите по ссылке",
        "Срочно обновите данные банковской карты",
        "Подписка продлена, чтобы отменить перейдите по ссылке",
        "Бонус за регистрацию 5000 рублей",
        "Осторожно, кто-то пытался войти в ваш аккаунт",
        "Ты выиграл билет на концерт Басты, забери",
        "Халява, забирай промокод на 10000 рублей",
        "Срочно подтверди перевод денег по ссылке",
        "Забери свой криптокошелек с 1 биткоином",
        "Мошенники украли ваш номер карты, проверьте",
        "Фейковый счет на ваше имя, разберитесь",
        "Вы подписаны на рассылку, чтобы отключить нажмите",
        "Вашему ребенку грозит опасность, перейдите по ссылке",
        "Бесплатный секс по видеочату с моделями",
        "Анонимный чат с девушками твоего города",
        "Заработай на играх, просто ставя лайки",
        "Вы наблюдаете за вами? Узнайте правду по ссылке",
        "Бесплатные обеды для всех, заберите купон",
        "Крем от морщин с эффектом лифтинга, 1 рубль",
        "Беспроигрышная ставка на спорт сегодня",
        "Акция: три товара по цене одного",
        "Вернем деньги за неудачные покупки, напишите нам",
        "Сайт знакомств для серьезных отношений, регистрация бесплатно",
        "Вы получили голосовое сообщение, прослушайте по ссылке",
        "Ваше фото опубликовали на порно сайте, удалите здесь",
        "1000 рублей за подписку на нас в Instagram",
        "Стань моделью на час, хороший заработок",
        "Дядя из Америки оставил вам наследство",
        "Недвижимость в Сочи от застройщика без %",
        "Банкротство физических лиц под ключ быстро",
        "Как получить налоговый вычет в 3 раза больше?",
        "Похудей на 20 кг за месяц, перейдя по ссылке",
        "Бесплатный пробник супер-средства для волос",
        "Ваш телефон в черном списке, проверьте",
        "Не плати кредиты — законный способ",
        "Срочный выкуп автомобилей любой модели",
        "Официальное трудоустройство в Европе без языка",
        "Мобильный оператор дарит вам 1000 гигабайт",
        "Перейди и получи скидку в любимом магазине",
        "Закрытый клуб инвесторов приглашает вас",

        # Non-spam examples (0)
        "Привет, как дела? Завтра встреча в 10:00",
        "Отчет по проекту за апрель прилагается",
        "Напоминание о оплате счета №123",
        "Доброе утро! Пожалуйста, проверьте вложения",
        "Расписание конференции на следующей неделе",
        "Завтра встреча в 11:00 у офиса",
        "Отчет за май готов, смотри в приложении",
        "Коллеги, прошу утвердить план на июнь",
        "Договор подписан, сканы в письме",
        "Техническое задание на разработку сайта",
        "Приглашаем на корпоративный обед 15 мая",
        "Протокол совещания от 12.04.2025",
        "Напоминание: сдача отчета по налогам до 20 числа",
        "Зарплата за апрель перечислена",
        "Запланировано обновление сервера в субботу",
        "Поздравляем с успешным завершением проекта",
        "Справка о доходах готова, можно забрать",
        "Ответ на ваше обращение №567",
        "Рассылка новостей компании (можно отписаться)",
        "Анкета обратной связи для клиентов",
        "Документы на визу готовы, приходите забирать",
        "Чек об оплате интернета за май",
        "Квитанция на оплату коммунальных услуг",
        "Друзья, идем в кино в пятницу?",
        "Мама, купи хлеба по дороге домой",
        "Сергей, напомни, пожалуйста, про дедлайн",
        "Доставка вашего заказа ожидается завтра с 10 до 12",
        "Ваш билет на поезд Москва — Питер",
        "Поздравляем с днем рождения! Желаем счастья",
        "Фото с вчерашней встречи одноклассников",
        "Скидочный купон в Пятерочку (по вашей карте)",
        "Регистрация на вебинар по менеджменту"
    ]

    labels = [1] * 67 + [0] * 33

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