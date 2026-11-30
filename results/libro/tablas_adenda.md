# Tablas de la adenda (generadas)

## Tabla 21. Corridas del laboratorio por etapa

| Etapa | Corridas | Variantes | Acciones | Horizontes |
|---|---|---|---|---|
| Diagnóstico del techo | 16 | 5 | META, NVDA | 20 |
| Ronda 1 | 94 | 45 | META | 20 |
| Ronda 2 | 161 | 2 | META, MSFT, NVDA | 10, 20, 30 |
| Ronda 2, exploratoria | 54 | 2 | META, MSFT, NVDA | 10, 20, 30 |
| Ronda 2, sensibilidad | 81 | 1 | META, MSFT, NVDA | 10, 20, 30 |
| Ronda 3 | 54 | 1 | AMZN, GOOGL | 10, 20, 30 |
| Reproducción de un modelo final | 1 | 1 | META | 20 |
| Total | 461 | 53 |  |  |

## Insumo para la Tabla 22

| Etiqueta | h | Muestreo | Entradas | Modelo | Preselección | Habilidad V-a | Habilidad V-b | Acciones con habilidad positiva en V-b | Retorno neto por operación en V-b | Señal clara |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 20 | noslap | F0 | LR | secundaria | 0,015 | +0,010 | 5 de 5 | −0,047 % | no |
| E1 | 20 | noslap | F0 | LR | secundaria | 0,015 | +0,008 | 4 de 5 | −0,046 % | no |
| E2 | 20 | noslap | F2 | LR | secundaria | 0,020 | −0,004 | 2 de 5 | −0,050 % | no |
| E3k1 | 30 | noslap | F3 | HGB | secundaria | 0,025 | +0,012 | 4 de 5 | −0,043 % | no |
| E3k2 | 30 | min | F3 | LR | principal | 0,082 | +0,009 | 2 de 5 | −0,053 % | no |

Combinaciones evaluadas en V-b: 14. Con señal clara: 0.

## Tabla 23. Precisión implícita frente a precisión obtenida

| Acción | h | π_train | p* | Precisión V1 | Precisión V2 | Precisión V3 | Máxima de 9 | Brecha media | Modelos ≥ p* |
|---|---|---|---|---|---|---|---|---|---|
| AMZN | 10 | 0,3764 | 0,5335 | 0,4057 | 0,4000 | 0,4057 | 0,4060 | −0,1297 | 0 |
| AMZN | 20 | 0,4122 | 0,5264 | 0,4266 | 0,4240 | 0,4266 | 0,4378 | −0,1007 | 0 |
| AMZN | 30 | 0,4301 | 0,5235 | 0,4404 | 0,4455 | 0,4404 | 0,4494 | −0,0814 | 0 |
| GOOGL | 10 | 0,3718 | 0,5404 | 0,4165 | 0,4241 | 0,4165 | 0,4275 | −0,1214 | 0 |
| GOOGL | 20 | 0,4144 | 0,5370 | 0,4508 | 0,4522 | 0,4507 | 0,4560 | −0,0857 | 0 |
| GOOGL | 30 | 0,4306 | 0,5322 | 0,4700 | 0,4625 | 0,4710 | 0,4752 | −0,0644 | 0 |
| META | 10 | 0,3879 | 0,5286 | 0,4180 | 0,4169 | 0,4180 | 0,4199 | −0,1110 | 0 |
| META | 20 | 0,4197 | 0,5235 | 0,4379 | 0,4374 | 0,4379 | 0,4411 | −0,0858 | 0 |
| META | 30 | 0,4333 | 0,5195 | 0,4426 | 0,4410 | 0,4426 | 0,4440 | −0,0774 | 0 |
| MSFT | 10 | 0,3390 | 0,5436 | 0,3991 | 0,3945 | 0,3991 | 0,4006 | −0,1461 | 0 |
| MSFT | 20 | 0,3880 | 0,5410 | 0,4378 | 0,4397 | 0,4378 | 0,4412 | −0,1026 | 0 |
| MSFT | 30 | 0,4123 | 0,5397 | 0,4545 | 0,4509 | 0,4544 | 0,4594 | −0,0865 | 0 |
| NVDA | 10 | 0,4256 | 0,5266 | 0,4374 | 0,4385 | 0,4373 | 0,4400 | −0,0889 | 0 |
| NVDA | 20 | 0,4499 | 0,5241 | 0,4478 | 0,4419 | 0,4478 | 0,4493 | −0,0783 | 0 |
| NVDA | 30 | 0,4617 | 0,5228 | 0,4588 | 0,4622 | 0,4587 | 0,4646 | −0,0629 | 0 |

## Tabla 24. Log loss en la prueba frente al predictor constante

| h | Versión | Log loss del modelo | Log loss constante π_train | Diferencia | Modelos con menor log loss |
|---|---|---|---|---|---|
| 10 | V1 | 0,66219 | 0,66688 | −0,00469 | 15 de 15 |
| 10 | V2 | 0,66230 | 0,66688 | −0,00458 | 15 de 15 |
| 10 | V3 | 0,66219 | 0,66688 | −0,00469 | 15 de 15 |
| 20 | V1 | 0,67756 | 0,67986 | −0,00229 | 14 de 15 |
| 20 | V2 | 0,67765 | 0,67986 | −0,00221 | 14 de 15 |
| 20 | V3 | 0,67756 | 0,67986 | −0,00230 | 14 de 15 |
| 30 | V1 | 0,68283 | 0,68402 | −0,00119 | 12 de 15 |
| 30 | V2 | 0,68270 | 0,68402 | −0,00132 | 12 de 15 |
| 30 | V3 | 0,68273 | 0,68402 | −0,00129 | 12 de 15 |
| Todos | V1 | 0,67420 | 0,67692 | −0,00272 | 41 de 45 |
| Todos | V2 | 0,67422 | 0,67692 | −0,00270 | 41 de 45 |
| Todos | V3 | 0,67416 | 0,67692 | −0,00276 | 41 de 45 |

