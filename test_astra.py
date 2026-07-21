# =============================================================
# test_astra.py
# Pruebas básicas de Astra, sin llamar a ningún modelo real.
#
# Corre con:
#   python -m unittest test_astra.py
# =============================================================

import unittest

from data_loader import load_dataset
from code_executor import execute_code
from astra_agent import AstraAgent, MEMORY_LIMIT


class TestDataLoader(unittest.TestCase):

    def test_carga_el_dataset(self):
        df = load_dataset("dataset.csv")
        self.assertGreater(len(df), 0)
        self.assertIn("producto", df.columns)
        self.assertIn("ventas", df.columns)

    def test_archivo_inexistente_da_error_claro(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("no_existe.csv")


class TestCodeExecutor(unittest.TestCase):

    def setUp(self):
        self.df = load_dataset("dataset.csv")

    def test_ejecuta_codigo_valido(self):
        code = "resultado = df['ventas'].sum()"
        resultado, error = execute_code(code, self.df)
        self.assertIsNone(error)
        self.assertAlmostEqual(resultado, self.df["ventas"].sum())

    def test_bloquea_operaciones_peligrosas(self):
        for code in [
            "import os\nresultado = 1",
            "resultado = open('archivo.txt').read()",
            "resultado = eval('1+1')",
        ]:
            resultado, error = execute_code(code, self.df)
            self.assertIsNone(resultado)
            self.assertIsNotNone(error)
            self.assertIn("bloqueada", error)

    def test_falla_controlado_sin_variable_resultado(self):
        code = "x = 1 + 1"
        resultado, error = execute_code(code, self.df)
        self.assertIsNone(resultado)
        self.assertIn("resultado", error)

    def test_no_modifica_el_dataframe_original(self):
        filas_antes = len(self.df)
        code = "df.drop(df.index, inplace=True)\nresultado = 'listo'"
        execute_code(code, self.df)
        self.assertEqual(len(self.df), filas_antes)


class TestMemoria(unittest.TestCase):

    def setUp(self):
        # use_ollama=True no hace ninguna llamada de red al crear el cliente,
        # así que podemos probar la memoria sin un modelo real corriendo.
        self.agent = AstraAgent(dataset_path="dataset.csv", use_ollama=True)

    def test_memoria_conserva_maximo_tres(self):
        for i in range(5):
            self.agent._remember(f"pregunta {i}", "resultado", f"respuesta {i}")

        self.assertEqual(len(self.agent.memory), MEMORY_LIMIT)
        self.assertEqual(self.agent.memory[-1]["question"], "pregunta 4")
        self.assertEqual(self.agent.memory[0]["question"], "pregunta 2")

    def test_clear_memory_vacia_la_memoria(self):
        self.agent._remember("¿algo?", "resultado", "respuesta")
        self.agent.clear_memory()
        self.assertEqual(self.agent.memory, [])


if __name__ == "__main__":
    unittest.main()
