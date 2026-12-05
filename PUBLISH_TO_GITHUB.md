# Публикация репозитория на GitHub

В текущем архиве подготовлены исходники и GitHub-структура, но сам удалённый репозиторий нужно создать в вашем аккаунте GitHub.

## 1. Создайте пустой репозиторий

1. Откройте <https://github.com/new>.
2. Название: `delivery-delay-risk`.
3. Описание: `Учебное ML-приложение для прогнозирования риска задержки доставки на PyTorch и FastAPI`.
4. Выберите Public или Private в зависимости от требований преподавателя.
5. Не отмечайте `Add a README`, `.gitignore` или License: эти файлы уже подготовлены в проекте.
6. Нажмите **Create repository**.

## 2. Отправьте проект из PowerShell

Откройте терминал в корневой папке `delivery_delay_ml` (там, где находится `README.md`) и выполните команды. Замените `YOUR_GITHUB_USERNAME` на свой GitHub username.

```powershell
git init -b main
git add .
git status --short
git commit -m "Initial commit: Delivery Delay Risk ML application"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/delivery-delay-risk.git
git push -u origin main
```

Перед `git commit` проверьте `git status --short`: в списке не должно быть `.env`, `.venv/`, `artifacts/`, паролей или токенов. `.gitignore` уже исключает эти файлы и каталоги.

## 3. Рекомендуемые настройки GitHub

- Description: `Учебное ML-приложение для прогнозирования риска задержки доставки на PyTorch и FastAPI`.
- Topics: `machine-learning`, `pytorch`, `fastapi`, `python`, `rest-api`, `classification`, `google-colab`.
- Default branch: `main`.
- После первого push откройте вкладку **Actions** и дождитесь завершения workflow `CI`.

## 4. Важно

Не публикуйте реальные пароли, `.env`, приватные данные и временные секреты из Colab. Для публичного проекта используйте только демонстрационные синтетические данные. Лицензия в проект пока не добавлена: выберите её отдельно перед разрешением повторного использования кода другими людьми.
