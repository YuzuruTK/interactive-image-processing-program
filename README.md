# PDI Studio — Processamento Digital de Imagens

Aplicação gráfica para carregar imagens, aplicar filtros e transformações digitais, visualizar os resultados em tempo real e salvar a imagem processada.

## Tecnologias

- **Python 3.11+**
- **PySide6** — Interface gráfica
- **OpenCV** — Processamento de imagens
- **NumPy** — Operações matriciais
- **Pillow** — Conversão de formatos

## Requisitos

- [UV](https://docs.astral.sh/uv/) instalado

## Instalação e execução

```bash
# Instalar dependências
uv sync

# Executar
uv run src/main.py
```

## Funcionalidades

### Filtros
| Filtro | Descrição |
|---|---|
| Gaussiano | Suavização por distribuição gaussiana |
| Mediana | Remoção de ruído sal-e-pimenta |
| Laplaciano | Realce de bordas por segunda derivada |
| Sobel | Detecção de bordas (gradiente X e Y) |

### Transformações
| Transformação | Controle |
|---|---|
| Brilho | Slider 0–100 (50 = neutro) |
| Contraste | Slider 0–100 (50 = neutro) |
| Binarização | Slider 0–100 (limiar) |
| Tons de Cinza | Botão toggle |
| Inverter Cores | Botão toggle |
| Isolar Cor | Combo + botão toggle |

### Salvar
Exporta a imagem processada em PNG, JPEG ou BMP.

## Estrutura

```
image-processor/
├── assets/          # 4 imagens pré-definidas
├── src/
│   ├── main.py
│   ├── ui/          # Interface gráfica (PySide6)
│   ├── filters/     # Filtros de imagem (OpenCV)
│   ├── transforms/  # Transformações (OpenCV + NumPy)
│   └── services/    # Carregamento e salvamento
└── pyproject.toml
```
