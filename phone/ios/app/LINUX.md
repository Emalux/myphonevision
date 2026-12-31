# Compilar o app no Linux (xtool)

**Experimental:** usa o `xtool` 2.0 beta, que compila o projeto Xcode no Linux. O app
ainda precisa ser assinado e instalado com o iloader, como antes.

A biblioteca do ALVR (Rust) continua sendo feita num Mac do GitHub, pelo workflow.

## Preparar o Arch Linux (uma vez)

Precisa de uns 50 GB livres.

1. Pacotes:
   `sudo pacman -S --needed wine zip unzip git fuse2 icu krb5 zlib lttng-ust openssl usbmuxd`
2. **Swift 6.4** ou mais novo: <https://swift.org/install/linux> (ou o pacote `swift-bin` do AUR,
   se a versao for 6.4+). Confira com `swift --version`.
3. **xtool 2.0 beta** (a versao "latest" ainda e a 1.x, que nao serve):

   ```bash
   curl -fLo xtool https://github.com/xtool-org/xtool/releases/download/2.0.0-beta.6/xtool-x86_64.AppImage
   chmod +x xtool && sudo mv xtool /usr/local/bin/
   ```
4. Baixe no navegador, em <https://developer.apple.com/download/all/> (pede Apple ID):
   - **Xcode 27.1** (`.xip`)
   - **Metal Developer Tools for Windows** (`.exe`)
5. Com o mesmo usuario que vai rodar o runner:

   ```bash
   xtool xcode install ~/Downloads/Xcode_27.1.xip
   xtool metal-toolchain install ~/Downloads/NOME_DO_INSTALADOR.exe
   sh linux-check.sh
   ```

## Runner do GitHub

No repositorio: Settings > Actions > Runners > New self-hosted runner > **Linux, x64**.
Siga os comandos da pagina (nao precisa do `installdependencies.sh`, os pacotes acima bastam)
e rode `./run.sh`, ou `sudo ./svc.sh install && sudo ./svc.sh start` para ficar como servico.

Como o repositorio e publico, deixe em Settings > Actions > General a aprovacao obrigatoria
para colaboradores de fora.

## Compilar

Actions > **Compilar IPA (Linux, xtool)** > Run workflow > branch `compilador-linux`.

Na mao, dentro desta pasta e com o `ALVRClientCore.xcframework` baixado aqui:
`xtool dev build -c release --ipa`
