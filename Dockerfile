# 1️⃣ Base image
FROM python:3.10-slim

# 2️⃣ Set working directory
WORKDIR /app

# 3️⃣ Install system dependencies (required for soundfile)
# it means think of it like the apt-get-update as sudo apt update
# apt-get-install-y as the install automatically as yes
# libsndfile1 as the import soundfile in python
# git for the some huggingface models are download using git also it is recommended 
# rm -rf /var/lib/apt/lists/* as the reduce docker image size and keep image clean 
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# 4️⃣ Copy requirements first (for caching)
COPY requirements.txt .

# 5️⃣ Upgrade pip
RUN pip install --upgrade pip

# 7️⃣ Install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 8️⃣ Copy project files
COPY . .

# 9️⃣ Expose Flask port
EXPOSE 5000

# 🔟 Run Flask app
CMD ["python", "app.py"]
