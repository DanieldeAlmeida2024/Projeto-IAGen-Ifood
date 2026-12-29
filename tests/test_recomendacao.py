import tempfile
import unittest
from pathlib import Path
from src.recomendacao import carregar_interacoes, recomendar

class TestesRecomendacao(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.arquivo = Path(self.tmp.name) / 'pedidos.csv'
        self.arquivo.write_text('user_id,item_id,order_count\n1,10,5\n1,11,2\n2,12,8\n3,13,7\n', encoding='utf-8')
    def tearDown(self): self.tmp.cleanup()

    def test_rejeita_mesma_coluna_obrigatoria_duas_vezes(self):
        for coluna in ("user_id", "item_id", "order_count"):
            self.arquivo.write_text(
                f"user_id,item_id,order_count,{coluna}\n1,2,4,98\n", encoding="utf-8"
            )
            with self.subTest(coluna=coluna), self.assertRaisesRegex(ValueError, coluna):
                carregar_interacoes(self.arquivo)

    def test_aceita_coluna_auxiliar_antes_das_obrigatorias(self):
        self.arquivo.write_text("nota,item_id,user_id,order_count\nx,2,1,4\n", encoding="utf-8-sig")
        self.assertEqual([(1, 2, 4)], carregar_interacoes(self.arquivo))

    def test_recomenda_mesmos_itens_com_leitura_em_fluxo(self):
        dados = carregar_interacoes(self.arquivo)
        esperado = recomendar(dados, 1)
        self.assertTrue(esperado)
        self.assertEqual(esperado, recomendar(iter(dados), 1))

    def test_booleanos_nao_sao_ids_ou_limites(self):
        dados = carregar_interacoes(self.arquivo)
        for usuario, limite in [(True, 5), (False, 5), (1, True), (1, False)]:
            with self.subTest(usuario=usuario, limite=limite):
                with self.assertRaises(ValueError):
                    recomendar(dados, usuario, limite)

    def test_carregamento(self):
        self.assertEqual(4, len(carregar_interacoes(self.arquivo)))
    def test_exclui_itens_ja_consumidos(self):
        recomendacoes = recomendar(carregar_interacoes(self.arquivo), usuario=1, limite=3)
        self.assertEqual([12, 13], [x['item_id'] for x in recomendacoes])
    def test_cold_start(self):
        recomendacoes = recomendar(carregar_interacoes(self.arquivo), usuario=99, limite=2)
        self.assertEqual([12, 13], [x['item_id'] for x in recomendacoes])
    def test_limite_invalido(self):
        with self.assertRaises(ValueError): recomendar([], 1, 0)
    def test_csv_incorreto(self):
        self.arquivo.write_text('nome,valor\nA,1\n', encoding='utf-8')
        with self.assertRaises(ValueError): carregar_interacoes(self.arquivo)

    def test_csv_com_cabecalhos_repetidos(self):
        self.arquivo.write_text(
            'user_id,item_id,order_count\n1,10,2\n'
            'user_id,item_id,order_count\n2,20,3\n', encoding='utf-8'
        )
        self.assertEqual([(1, 10, 2), (2, 20, 3)], carregar_interacoes(self.arquivo))
