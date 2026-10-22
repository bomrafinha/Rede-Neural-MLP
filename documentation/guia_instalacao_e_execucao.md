# 🛠️ Guia de Instalação, Configuração do Ruby e Execução do Projeto

Este guia detalha o passo a passo completo para configurar o ambiente de desenvolvimento em diferentes sistemas operacionais (**Kubuntu 26.04**, **Fedora 44**, **Windows 10** e **Windows 11**) utilizando Ruby puro e o gerenciador de versões `rbenv`, além de orientações para clonar e rodar o projeto.

---

## 📌 Sumário
1. [Requisitos Mínimos](#1-requisitos-mínimos)
2. [Instalação no Linux Kubuntu 26.04 (Base Ubuntu/Debian)](#2-instalação-no-linux-kubuntu-2604-base-ubuntudebian)
3. [Instalação no Linux Fedora 44 (Base RHEL/DNF)](#3-instalação-no-linux-fedora-44-base-rheldnf)
4. [Instalação no Windows 10 e Windows 11](#4-instalação-no-windows-10-e-windows-11)
   - [Opção 1: RubyInstaller Nativo (Recomendada para Windows Puro)](#opção-1-rubyinstaller-nativo-recomendada-para-windows-puro)
   - [Opção 2: WSL2 (Ambiente Linux idêntico no Windows)](#opção-2-wsl2-ambiente-linux-idêntico-no-windows)
5. [Como Rodar o Projeto](#5-como-rodar-o-projeto)
6. [Resolução de Problemas Comuns (Troubleshooting)](#6-resolução-de-problemas-comuns-troubleshooting)

---

## 1. Requisitos Mínimos

- **Ruby**: Versão 4.0.2 recomendada (ou 3.3+ com Prism/YJIT).
- **Sem Dependências Externas**: Nenhuma biblioteca de Machine Learning é necessária. O projeto utiliza exclusivamente a **Standard Library** do Ruby (`csv`, `json`, `mathn`/`Math`, `fileutils`).
- **Git**: Para clonar o repositório.

---

## 2. Instalação no Linux Kubuntu 26.04 (Base Ubuntu/Debian)

No Kubuntu (e outras distribuições baseadas em Ubuntu), o Ruby pode ser compilado de forma limpa e isolada usando o `rbenv`.

### Passo 2.1: Instalar Dependências de Compilação
Abra o Konsole (terminal) e execute:
```bash
sudo apt update
sudo apt install -y build-essential libssl-dev zlib1g-dev libreadline-dev \
                    libyaml-dev libffi-dev git curl
```

### Passo 2.2: Instalar o `rbenv` e o plugin `ruby-build`
```bash
# Clonar rbenv
git clone https://github.com/rbenv/rbenv.git ~/.rbenv

# Compilar extensões dinâmicas do rbenv para maior velocidade (opcional, mas recomendado)
cd ~/.rbenv && src/configure && make -C src

# Adicionar rbenv ao PATH do shell (~/.bashrc ou ~/.zshrc)
echo 'export PATH="$HOME/.rbenv/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(rbenv init - bash)"' >> ~/.bashrc
source ~/.bashrc

# Instalar o ruby-build (responsável por baixar e compilar versões do Ruby)
git clone https://github.com/rbenv/ruby-build.git "$(rbenv root)"/plugins/ruby-build
```

### Passo 2.3: Instalar e Ativar o Ruby 4.0.2
```bash
# Listar versões disponíveis (opcional)
rbenv install -l | grep 4.0

# Instalar a versão 4.0.2
rbenv install 4.0.2

# Definir a versão global ou local
rbenv global 4.0.2
rbenv rehash

# Confirmar a instalação
ruby -v
# Deve exibir: ruby 4.0.2 (...) +PRISM [x86_64-linux]
```

---

## 3. Instalação no Linux Fedora 44 (Base RHEL/DNF)

No Fedora, os pacotes de compilação utilizam o gerenciador `dnf`.

### Passo 3.1: Instalar Dependências de Compilação
Abra o terminal e execute:
```bash
sudo dnf groupinstall "Development Tools" -y
sudo dnf install -y openssl-devel zlib-devel readline-devel \
                    libyaml-devel libffi-devel git curl
```

### Passo 3.2: Instalar o `rbenv`
```bash
git clone https://github.com/rbenv/rbenv.git ~/.rbenv
echo 'export PATH="$HOME/.rbenv/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(rbenv init - bash)"' >> ~/.bashrc
source ~/.bashrc

git clone https://github.com/rbenv/ruby-build.git "$(rbenv root)"/plugins/ruby-build
```

### Passo 3.3: Compilar e Ativar o Ruby
```bash
rbenv install 4.0.2
rbenv global 4.0.2
rbenv rehash

ruby -v
```

---

## 4. Instalação no Windows 10 e Windows 11

Existem duas formas suportadas de rodar o projeto no Windows:

### Opção 1: RubyInstaller Nativo (Recomendada para Windows Puro)
Esta opção instala o Ruby diretamente no Windows para uso no PowerShell ou Prompt de Comando (CMD).

1. Acesse o site oficial: [rubyinstaller.org](https://rubyinstaller.org/downloads/)
2. Baixe a versão mais recente com Devkit (ex: **Ruby+Devkit 4.0.x** ou **3.3.x (x64)**).
3. Execute o instalador `.exe`:
   - ✅ Marque a opção: *"Add Ruby executables to your PATH"*.
   - ✅ Marque a opção: *"Associate .rb and .rbw files with this Ruby installation"*.
4. Ao final da instalação, marque para rodar o `ridk install` e pressione `Enter` na opção `1,3` para instalar as ferramentas base de C/C++ do MSYS2 (garante compatibilidade total).
5. Abra um **novo PowerShell** ou **CMD** e confirme:
   ```powershell
   ruby -v
   ```

### Opção 2: WSL2 (Ambiente Linux idêntico no Windows)
Se você utiliza o **WSL2** (Windows Subsystem for Linux), pode ter uma instância idêntica ao Kubuntu dentro do seu Windows:

1. No PowerShell como Administrador:
   ```powershell
   wsl --install -d Ubuntu
   ```
2. Reinicie o computador se solicitado e abra o terminal do Ubuntu.
3. Siga exatamente os passos da **Seção 2 (Kubuntu 26.04)** dentro do terminal WSL.

---

## 5. Como Rodar o Projeto

### Passo 5.1: Clonar o Repositório
No terminal (Linux, WSL ou PowerShell):
```bash
git clone https://github.com/bomrafinha/Rede-Neural-MLP.git
cd Rede-Neural-MLP
```

Se estiver utilizando `rbenv` e quiser fixar a versão para este repositório:
```bash
rbenv local 4.0.2
```

### Passo 5.2: Auditar e Inspecionar o Dataset da NBA
Execute o comando em Ruby puro para verificar os dados:
```bash
ruby -r csv -e '
rows = CSV.read("documentation/dataset.csv", headers: true)
puts "Linhas carregadas: #{rows.size}"
counts = Hash.new(0)
rows.each { |r| counts[r["Performance"]] += 1 }
puts "Distribuição das classes: #{counts.inspect}"
'
```

### Passo 5.3: Executar a Suíte de Testes do Motor MLP
Para rodar os testes unitários sem dependências externas:
```bash
ruby -Imlp_engine/lib mlp_engine/test/test_suite.rb
# ou individualmente:
ruby -Imlp_engine/lib mlp_engine/test/data_test.rb
ruby -Imlp_engine/lib mlp_engine/test/math_test.rb
```

### Passo 5.4: Executar o Treinamento da Rede Neural
```bash
ruby mlp_engine/bin/train.rb
```
O script de treinamento:
- Realizará a limpeza das transferências (`Tm == 'TOT'`) e tratamento de nulos;
- Fará a divisão estratificada 80/20 de treino e teste;
- Normalizará as variáveis com Min-Max scaling baseado no treino;
- Executará o ciclo de Forward e Backpropagation;
- Exibirá a perda de treino e teste por época;
- **Exportará os resultados para a pasta compartilhada `output/` na raiz**:
  - `output/historico_treinamento.csv`: evolução de perdas e acurácias por época;
  - `output/metricas_finais.json`: matriz de confusão e métricas consolidadas;
  - `output/predicoes_jogadores.csv`: predições detalhadas por atleta para consumo da futura aplicação visual Rails em `dashboard/`.

### Passo 5.5: Executar pelo VS Code
Se abrir o projeto no VS Code (`code .`), pressione `Ctrl+Shift+P` (ou `F1`), selecione `Tasks: Run Task` e escolha:
- `Audit Dataset`
- `Train Neural Network`
- `Run Tests`

---

## 6. Resolução de Problemas Comuns (Troubleshooting)

### 1. "ruby: command not found" no Linux após abrir novo terminal
- **Causa**: O `rbenv` não foi inicializado no perfil do shell.
- **Solução**: Verifique se as linhas abaixo estão no arquivo `~/.bashrc` (ou `~/.zshrc` se usar Zsh):
  ```bash
  export PATH="$HOME/.rbenv/bin:$PATH"
  eval "$(rbenv init - bash)"
  ```
  Recarregue com `source ~/.bashrc`.

### 2. Caracteres acentuados corrompidos no terminal Windows (CMD/PowerShell)
- **Causa**: O console do Windows pode estar utilizando página de código ANSI/OEM legada.
- **Solução**: Antes de rodar os scripts Ruby, configure o terminal para UTF-8:
  ```powershell
  chcp 65001
  ```

### 3. Fim de linha diferente (CRLF vs LF) entre Windows e Linux
- **Causa**: O Git no Windows converte quebras de linha para CRLF (`\r\n`), enquanto o Linux utiliza LF (`\n`).
- **Solução**: Configure o Git para manter os arquivos intactos:
  ```bash
  git config core.autocrlf false
  ```

### 4. Permissão Negada ao rodar scripts
No Linux, garanta permissão de execução caso execute diretamente como binário:
```bash
chmod +x bin/train.rb
```
