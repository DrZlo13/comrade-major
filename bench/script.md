# ASR bench: recording script

## How to record

- Microphone: the MacBook's built-in mic, normal room, normal distance. Optional: block A a second time on the phone or AirPods.
- Speak at your usual pace, as when you dictate a task. Don't over-enunciate.
- **One file per block** (A, B, C, D, E, F). Leave a **~2 s pause** between phrases and read them in order. Do not say the numbers of the phrases.
- If you stumble, just say the phrase again after the pause; I'll fix the reference.
- Numbers, IPs and ports: say them the way you naturally would.
- Any format (m4a, wav, a Telegram voice message). Send them in the chat or put them in `~/work/lab/infra/.hqc/in/asr-bench/`.

## A. Dictating tasks to agents

A01. Зайди на llm-server и посмотри, почему арбитр не переключает модель на Qwen.
A02. Проверь логи контейнера в docker-lxc, там что-то падает после рестарта.
A03. Добавь карточку на homepage для нового сервиса и не забудь про health check.
A04. Сделай пулл-реквест с этими изменениями, но без лишних коммитов.
A05. Посмотри в Grafana, сколько памяти съедает VictoriaMetrics за последнюю неделю.
A06. Открой порт на роутере только для dmz-edge, остальное не трогай.
A07. Перезапусти Basalt в режиме mmap и замерь скорость генерации на длинном контексте.
A08. Напиши Герми, чтобы напомнил мне завтра в десять утра про бэкапы на Synology.
A09. Почему этот деплой опять откатился? Разберись и расскажи, что сломалось.
A10. Сравни Strata и Basalt по токенам в секунду при контексте в сорок шесть тысяч.
A11. Обнови конфиг prod.toml, но сначала сохрани старую версию рядом.
A12. Запусти бенчмарк в фоне и пришли результат в Telegram, когда закончится.
A13. Подними тестовый WebSocket-сервер и проверь, что он принимает аудио на двадцати четырёх килогерцах.
A14. Удали старые образы из registry, но оставь последние три версии каждого.
A15. Глянь, не забит ли диск на pve, и если забит, скажи, что можно почистить.

## B. Numbers, addresses, dates

B01. Сервер мониторинга живёт на 192.168.1.20, порт 8428.
B02. Арбитр слушает на портах 8082, 8189 и 8190.
B03. Перенеси созвон на четверг, двенадцатое декабря, на половину третьего.
B04. Бойлер потребляет примерно 3,5 киловатта, а чайник около двух.
B05. Влажность держим в пределах от 50 до 55 процентов.
B06. Видеокарта на 32 гигабайта, контекст миллион токенов, скорость около 400 токенов в секунду.

## C. Russian with English terms

C01. Сделай git rebase на main и потом force push в свою ветку.
C02. В этом PR сломался CI, посмотри, какой job упал.
C03. Поставь Silero VAD перед моделью и выстави intra op threads в два.
C04. Нужен reverse proxy через Cloudflare Access с отдельной политикой.
C05. Добавь в docker compose healthcheck и restart unless-stopped.
C06. Модель отдаёт streaming deltas, а в конце приходит completed с пунктуацией.

## D. Short commands and interruptions (say them quickly, naturally)

D01. Стоп.
D02. Подожди, не так.
D03. Да, давай.
D04. Нет, отмени последнее.
D05. Повтори ещё раз, пожалуйста.
D06. А что с этим?

## E. Everyday speech, long sentences

E01. Вчера вечером было холодно, поэтому я включил обогреватель в гостиной, хотя обычно стараюсь обходиться без него.
E02. Если завтра будет хорошая погода, поедем за город, а если нет, останемся дома и закажем пиццу.
E03. Когда ты в последний раз проверял, работают ли резервные копии? Мне кажется, давно.
E04. Я не уверен, что это хорошая идея: железо дорогое, а выигрыш по скорости пока непонятен.

## F. Free speech (3–5 min)

Talk about anything the way you normally speak to an agent: plans for the week, what's going on in the lab, how you'd like the hub to work. Pauses, "эээ" and self-corrections are fine — that's what we want to see. I'll make the reference transcript afterwards and you'll correct it.
