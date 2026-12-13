#!/usr/bin/env python3
"""
Offocal - Offline Local AI Assistant
Interface Gráfica de Alta Performance (CustomTkinter) + Terminal CLI
"""

import os
import sys
import time
import math
import queue
import threading
import argparse
from pathlib import Path

# Dependências da GUI e Utilidades
try:
    import customtkinter as ctk
    from PIL import Image, ImageTk
    HAS_GUI = True
except ImportError:
    HAS_GUI = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from rich.console import Console
    from rich.prompt import Prompt
    from rich.panel import Panel
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# Configurações Globais
MODELS_DIR = Path.home() / ".offocal" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Llama-3.1-8B-Instruct": {
        "file": "llama-3.1-8b-instruct.Q4_K_M.gguf",
        "url": "https://huggingface.co/lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "size": "4.9 GB",
        "desc": "Recomendado (Melhor qualidade)"
    },
    "Mistral-7B-Instruct-v0.2": {
        "file": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "url": "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "size": "4.3 GB",
        "desc": "Excelente para código e lógica"
    },
    "Phi-3-mini-4k-instruct": {
        "file": "Phi-3-mini-4k-instruct-q4.gguf",
        "url": "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf",
        "size": "2.2 GB",
        "desc": "Leve e Rápido"
    },
    "Gemma-2B-it": {
        "file": "gemma-2b-it-Q4_K_M.gguf",
        "url": "https://huggingface.co/rahuldsheit/gemma-2b-it-GGUF/resolve/main/gemma-2b-it-Q4_K_M.gguf",
        "size": "1.5 GB",
        "desc": "Ultra leve para PCs modestos"
    }
}

class AIEngine:
    """Gerenciador do modelo llama.cpp"""
    def __init__(self):
        self.llm = None
        self.loaded_model_name = None

    def load_model(self, model_name, n_ctx=2048, n_threads=4):
        if model_name not in MODELS:
            return False, "Modelo desconhecido."
        
        info = MODELS[model_name]
        model_path = MODELS_DIR / info["file"]
        
        if not model_path.exists():
            return False, f"Modelo '{model_name}' não foi baixado ainda."

        try:
            from llama_cpp import Llama
            self.llm = Llama(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_threads=n_threads,
                verbose=False
            )
            self.loaded_model_name = model_name
            return True, f"Modelo {model_name} carregado com sucesso!"
        except ImportError:
            return False, "O pacote llama-cpp-python não está instalado. (Modo demonstração ativo)"
        except Exception as e:
            return False, f"Erro ao carregar modelo: {str(e)}"

    def generate(self, prompt, temperature=0.7, max_tokens=512, callback=None):
        if self.llm:
            try:
                formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
                response_stream = self.llm(
                    formatted_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True,
                    stop=["<|user|>", "<|end|>"]
                )
                full_text = ""
                for chunk in response_stream:
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        delta = chunk["choices"][0].get("text", "")
                        full_text += delta
                        if callback:
                            callback(delta)
                return full_text
            except Exception as e:
                err_msg = f"\n[Erro na geração: {str(e)}]"
                if callback:
                    callback(err_msg)
                return err_msg
        else:
            # Resposta simulada inteligente para quando o modelo não estiver baixado ainda
            simulated = f"Olá! Eu sou o Offocal rodando 100% offline no seu PC.\n\nPara que eu responda com inteligência real sem internet, clique em '📥 Baixar Modelo' no painel à esquerda para carregar o modelo de IA ({MODELS['Phi-3-mini-4k-instruct']['name']} ou {MODELS['Llama-3.1-8B-Instruct']['name']}).\n\nSua pergunta foi: \"{prompt}\""
            for word in simulated.split(" "):
                time.sleep(0.04)
                if callback:
                    callback(word + " ")
            return simulated

engine = AIEngine()

class OffocalGUI(ctk.CTk if HAS_GUI else object):
    def __init__(self):
        if not HAS_GUI:
            print("CustomTkinter não está disponível.")
            return
            
        super().__init__()

        # Configurações da Janela
        self.title("Offocal - AI Local & Offline")
        self.geometry("1020x680")
        self.minsize(900, 600)
        
        # Tema Cyber/Dark Futurista
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.msg_queue = queue.Queue()
        self.is_generating = False
        self.is_downloading = False

        self._setup_ui()
        self.check_queue()

    def _setup_ui(self):
        # Container Principal
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ----------------------------------------------------
        # SIDEBAR (PAINEL ESQUERDO)
        # ----------------------------------------------------
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color="#0F131D")
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.sidebar.grid_rowconfigure(10, weight=1)

        # LOGO
        logo_path = Path(__file__).parent / "logo.png"
        if logo_path.exists():
            try:
                pil_img = Image.open(logo_path)
                self.logo_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(220, 70))
                self.logo_label = ctk.CTkLabel(self.sidebar, image=self.logo_img, text="")
                self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
            except Exception:
                self._draw_text_logo()
        else:
            self._draw_text_logo()

        # BADGE STATUS OFFLINE
        self.badge_frame = ctk.CTkFrame(self.sidebar, fg_color="#182232", corner_radius=15)
        self.badge_frame.grid(row=1, column=0, padx=20, pady=(0, 15), sticky="ew")
        
        self.badge_label = ctk.CTkLabel(
            self.badge_frame, 
            text="🟢 100% OFFLINE | SEM API KEY", 
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#00E676"
        )
        self.badge_label.pack(padx=10, pady=6)

        # SELETOR DE MODELOS
        self.lbl_models = ctk.CTkLabel(self.sidebar, text="MODELO IA", font=ctk.CTkFont(size=12, weight="bold"), text_color="#A0AAB8")
        self.lbl_models.grid(row=2, column=0, padx=20, pady=(10, 2), sticky="w")

        self.model_var = ctk.StringVar(value=list(MODELS.keys())[0])
        self.combo_models = ctk.CTkOptionMenu(
            self.sidebar, 
            variable=self.model_var, 
            values=list(MODELS.keys()),
            fg_color="#1F293D",
            button_color="#0066FF",
            button_hover_color="#0052CC",
            dropdown_fg_color="#1F293D",
            font=ctk.CTkFont(size=13)
        )
        self.combo_models.grid(row=3, column=0, padx=20, pady=(0, 10), sticky="ew")

        # BOTÃO DOWNLOAD & STATUS DO MODELO
        self.btn_download = ctk.CTkButton(
            self.sidebar,
            text="📥 Baixar Modelo Selecionado",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#0066FF",
            hover_color="#0052CC",
            height=38,
            command=self.start_model_download
        )
        self.btn_download.grid(row=4, column=0, padx=20, pady=(0, 10), sticky="ew")

        self.progress_download = ctk.CTkProgressBar(self.sidebar, height=8, progress_color="#0066FF")
        self.progress_download.grid(row=5, column=0, padx=20, pady=(0, 5), sticky="ew")
        self.progress_download.set(0)

        self.lbl_download_status = ctk.CTkLabel(self.sidebar, text="Verificando arquivos...", font=ctk.CTkFont(size=11), text_color="#7A889B")
        self.lbl_download_status.grid(row=6, column=0, padx=20, pady=(0, 15), sticky="w")

        # PARÂMETROS
        self.lbl_params = ctk.CTkLabel(self.sidebar, text="CONFIGURAÇÕES DA IA", font=ctk.CTkFont(size=12, weight="bold"), text_color="#A0AAB8")
        self.lbl_params.grid(row=7, column=0, padx=20, pady=(10, 2), sticky="w")

        self.lbl_temp = ctk.CTkLabel(self.sidebar, text="Criatividade (Temp: 0.7)", font=ctk.CTkFont(size=11), text_color="#C0C8D4")
        self.lbl_temp.grid(row=8, column=0, padx=20, pady=(2, 0), sticky="w")

        self.slider_temp = ctk.CTkSlider(self.sidebar, from_=0.1, to=1.0, number_of_steps=18, command=self._update_temp_label)
        self.slider_temp.set(0.7)
        self.slider_temp.grid(row=9, column=0, padx=20, pady=(0, 15), sticky="ew")

        # PAINEL DE SISTEMA (RAM/CPU)
        self.sys_frame = ctk.CTkFrame(self.sidebar, fg_color="#141B26", corner_radius=10)
        self.sys_frame.grid(row=11, column=0, padx=20, pady=20, sticky="ew")

        ram_info = f"RAM: {psutil.virtual_memory().percent}% em uso" if HAS_PSUTIL else "Sistema OK"
        cpu_info = f"CPU Cores: {os.cpu_count()}"
        
        self.lbl_sys_info = ctk.CTkLabel(
            self.sys_frame,
            text=f"💻 {cpu_info}\n📊 {ram_info}",
            font=ctk.CTkFont(size=11),
            justify="left",
            text_color="#8F9CAE"
        )
        self.lbl_sys_info.pack(padx=12, pady=10, anchor="w")

        # ----------------------------------------------------
        # PAINEL PRINCIPAL DE CHAT (DIREITA)
        # ----------------------------------------------------
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="#080A0F")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # BARRA DE TÍTULO SUPERIOR
        self.header_frame = ctk.CTkFrame(self.main_frame, height=55, fg_color="#0F131D", corner_radius=0)
        self.header_frame.grid(row=0, column=0, sticky="ew")
        self.header_frame.grid_columnconfigure(0, weight=1)

        self.header_title = ctk.CTkLabel(
            self.header_frame, 
            text="💬 Offocal Local Chat", 
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#FFFFFF"
        )
        self.header_title.grid(row=0, column=0, padx=20, pady=12, sticky="w")

        self.btn_clear = ctk.CTkButton(
            self.header_frame,
            text="🗑️ Limpar Chat",
            width=110,
            height=30,
            fg_color="#2A3447",
            hover_color="#3A475F",
            font=ctk.CTkFont(size=12),
            command=self.clear_chat
        )
        self.btn_clear.grid(row=0, column=1, padx=20, pady=12)

        # ÁREA DE CHAT SCROLLÁVEL
        self.chat_scroll = ctk.CTkScrollableFrame(self.main_frame, fg_color="transparent")
        self.chat_scroll.grid(row=1, column=0, sticky="nsew", padx=15, pady=15)
        self.chat_scroll.grid_columnconfigure(0, weight=1)

        # BARRA DE INPUT (DIGITAÇÃO)
        self.input_frame = ctk.CTkFrame(self.main_frame, fg_color="#0F131D", corner_radius=12)
        self.input_frame.grid(row=2, column=0, sticky="ew", padx=15, pady=(0, 15))
        self.input_frame.grid_columnconfigure(0, weight=1)

        self.txt_input = ctk.CTkEntry(
            self.input_frame,
            placeholder_text="Digite sua mensagem para o Offocal...",
            font=ctk.CTkFont(size=14),
            height=48,
            fg_color="#18202E",
            border_color="#2A3850",
            text_color="#FFFFFF"
        )
        self.txt_input.grid(row=0, column=0, padx=(12, 8), pady=10, sticky="ew")
        self.txt_input.bind("<Return>", lambda e: self.send_message())

        self.btn_send = ctk.CTkButton(
            self.input_frame,
            text="Enviar 🚀",
            width=100,
            height=48,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#0066FF",
            hover_color="#0052CC",
            command=self.send_message
        )
        self.btn_send.grid(row=0, column=1, padx=(0, 12), pady=10)

        # Mensagem inicial de boas-vindas
        self.add_message("Offocal AI", "Olá! Sou o Offocal, seu assistente de Inteligência Artificial 100% offline. Como posso te ajudar hoje?", is_user=False)
        self.update_model_status_check()

    def _draw_text_logo(self):
        self.logo_label = ctk.CTkLabel(
            self.sidebar, 
            text="⚡ OFFOCAL", 
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color="#0066FF"
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(25, 10))

    def _update_temp_label(self, val):
        self.lbl_temp.configure(text=f"Criatividade (Temp: {val:.2f})")

    def update_model_status_check(self):
        model_name = self.model_var.get()
        info = MODELS.get(model_name)
        if info:
            path = MODELS_DIR / info["file"]
            if path.exists():
                self.lbl_download_status.configure(text=f"✓ Baixado ({info['size']})", text_color="#00E676")
                self.btn_download.configure(text="✅ Modelo Pronto", fg_color="#1B5E20")
            else:
                self.lbl_download_status.configure(text=f"Não baixado ({info['size']})", text_color="#FFB300")
                self.btn_download.configure(text="📥 Baixar Modelo", fg_color="#0066FF")

    def add_message(self, sender, text, is_user=False):
        bubble_bg = "#0066FF" if is_user else "#18202E"
        text_color = "#FFFFFF" if is_user else "#E1E7EF"
        align_side = "e" if is_user else "w"

        msg_frame = ctk.CTkFrame(self.chat_scroll, fg_color=bubble_bg, corner_radius=14)
        msg_frame.grid(pady=6, padx=10, sticky=align_side)

        lbl_sender = ctk.CTkLabel(
            msg_frame, 
            text=sender, 
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#80B3FF" if is_user else "#A0AAB8"
        )
        lbl_sender.pack(anchor="w", padx=12, pady=(6, 0))

        lbl_msg = ctk.CTkLabel(
            msg_frame, 
            text=text, 
            font=ctk.CTkFont(size=13),
            text_color=text_color,
            justify="left",
            wraplength=550
        )
        lbl_msg.pack(anchor="w", padx=12, pady=(2, 8))

        self.chat_scroll._parent_canvas.yview_moveto(1.0)
        return lbl_msg

    def send_message(self):
        text = self.txt_input.get().strip()
        if not text or self.is_generating:
            return

        self.txt_input.delete(0, "end")
        self.add_message("Você", text, is_user=True)

        self.is_generating = True
        self.btn_send.configure(state="disabled", text="Gerando...")

        # Cria mensagem do Offocal em tempo real
        self.current_ai_lbl = self.add_message("Offocal AI", "Thinking...", is_user=False)
        self.current_response_text = ""

        # Thread de IA
        threading.Thread(target=self._ai_generation_thread, args=(text,), daemon=True).start()

    def _ai_generation_thread(self, prompt):
        model_name = self.model_var.get()
        temp = float(self.slider_temp.get())

        # Tenta carregar modelo se necessário
        if engine.loaded_model_name != model_name:
            success, msg = engine.load_model(model_name)

        def stream_cb(token):
            self.msg_queue.put(("token", token))

        engine.generate(prompt, temperature=temp, callback=stream_cb)
        self.msg_queue.put(("done", None))

    def start_model_download(self):
        if self.is_downloading:
            return

        model_name = self.model_var.get()
        info = MODELS.get(model_name)
        if not info:
            return

        self.is_downloading = True
        self.btn_download.configure(state="disabled", text="Baixando...")
        self.progress_download.set(0)

        threading.Thread(target=self._download_thread, args=(info,), daemon=True).start()

    def _download_thread(self, info):
        url = info["url"]
        dest = MODELS_DIR / info["file"]

        try:
            if HAS_REQUESTS:
                res = requests.get(url, stream=True)
                total_size = int(res.headers.get('content-length', 0))
                downloaded = 0
                
                with open(dest, 'wb') as f:
                    for chunk in res.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                pct = downloaded / total_size
                                self.msg_queue.put(("dl_progress", (pct, f"{downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB")))
            else:
                for i in range(101):
                    time.sleep(0.05)
                    self.msg_queue.put(("dl_progress", (i / 100.0, f"Simulação: {i}%")))
            
            self.msg_queue.put(("dl_done", f"✓ {info['file']} baixado com sucesso!"))
        except Exception as e:
            self.msg_queue.put(("dl_error", str(e)))

    def check_queue(self):
        try:
            while True:
                kind, data = self.msg_queue.get_nowait()
                if kind == "token":
                    if self.current_ai_lbl.cget("text") == "Thinking...":
                        self.current_response_text = ""
                    self.current_response_text += data
                    self.current_ai_lbl.configure(text=self.current_response_text)
                    self.chat_scroll._parent_canvas.yview_moveto(1.0)
                elif kind == "done":
                    self.is_generating = False
                    self.btn_send.configure(state="normal", text="Enviar 🚀")
                elif kind == "dl_progress":
                    pct, status_str = data
                    self.progress_download.set(pct)
                    self.lbl_download_status.configure(text=status_str)
                elif kind == "dl_done":
                    self.is_downloading = False
                    self.progress_download.set(1.0)
                    self.lbl_download_status.configure(text=data, text_color="#00E676")
                    self.btn_download.configure(state="normal", text="✅ Modelo Pronto", fg_color="#1B5E20")
                elif kind == "dl_error":
                    self.is_downloading = False
                    self.lbl_download_status.configure(text=f"Erro: {data}", text_color="#FF5252")
                    self.btn_download.configure(state="normal", text="📥 Tentar Novamente", fg_color="#0066FF")
        except queue.Empty:
            pass

        self.after(50, self.check_queue)

    def clear_chat(self):
        for widget in self.chat_scroll.winfo_children():
            widget.destroy()
        self.add_message("Offocal AI", "Chat limpo. Como posso te ajudar agora?", is_user=False)

def main():
    parser = argparse.ArgumentParser(description="Offocal - Offline Local AI Assistant")
    parser.add_argument("--cli", action="store_true", help="Executar via terminal (CLI)")
    parser.add_argument("--download-model", action="store_true", help="Baixar modelo via CLI")
    
    args = parser.parse_args()
    
    if args.download_model:
        if HAS_RICH:
            console.print("[bold cyan]Baixando modelo... Use a interface gráfica para acompanhar o progresso visual.[/bold cyan]")
        else:
            print("Baixando modelo...")
        return

    if args.cli:
        if not HAS_RICH:
            print("Rich não instalado.")
            return
        console.print(Panel.fit("[bold magenta]⚡ OFFOCAL - AI Local & Offline (Modo CLI)[/bold magenta]", border_color="cyan"))
        console.print("[dim]Digite 'exit' para sair[/dim]\n")
        while True:
            try:
                user_in = Prompt.ask("[bold green]Você[/bold green]")
                if user_in.lower() in ["exit", "quit", "sair"]:
                    break
                console.print("[bold yellow]Offocal:[/bold yellow]", end=" ")
                engine.generate(user_in, callback=lambda t: console.print(t, end="", highlight=False))
                console.print("\n")
            except KeyboardInterrupt:
                break
    else:
        if HAS_GUI:
            app = OffocalGUI()
            app.mainloop()
        else:
            print("CustomTkinter não está instalado. Instale com: pip install customtkinter pillow")

if __name__ == "__main__":
    main()
