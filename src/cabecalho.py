"""Contrato das colunas usadas pelos dois recomendadores."""

COLUNAS = ("user_id", "item_id", "order_count")


def validar_cabecalho(campos):
    if not campos or not set(COLUNAS).issubset(campos):
        raise ValueError("CSV deve conter user_id, item_id e order_count")
    for coluna in COLUNAS:
        if campos.count(coluna) > 1:
            raise ValueError(f"Coluna obrigatória duplicada no CSV: {coluna}")
