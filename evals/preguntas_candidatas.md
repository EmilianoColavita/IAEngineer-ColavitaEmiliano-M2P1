# Preguntas candidatas para el golden dataset (borrador de la fase 1)

Borrador para **revisar a mano** contra el corpus. En la fase 6 se convierten en `evals/dataset.jsonl`
y se les etiquetan los chunks esperados de cada estrategia. Las secciones se nombran como
`documento › sección`; la etiqueta por sección no depende de la estrategia de chunking.

Tipos: **directa** (repite palabras del documento), **sinónimo** (no las repite), **término exacto**
(nombre propio, canal o sigla: terreno de BM25), **cruce** (necesita más de un chunk/documento),
**distractor** (la respuesta convive con datos parecidos), **fuera de alcance** (no está en la base).

## Directas

| id | Pregunta | Evidencia | Respuesta esperada |
|---|---|---|---|
| D1 | ¿Cuántos días de vacaciones tengo por año? | hr › Licencias y Vacaciones | 14 días corridos (con más de 6 meses en la empresa) |
| D2 | ¿Cada cuánto vencen las contraseñas de Google Workspace? | it › Políticas de Contraseñas y MFA | Cada 90 días; mínimo 16 caracteres |
| D3 | ¿Qué aprobación necesito para una compra de USD 1500? | finance › Solicitud de Compras | Manager directo + VP del área |
| D4 | ¿Cada cuánto se renuevan las computadoras? | it › Equipos de Trabajo y Hardware | Cada 3 años |
| D5 | ¿Durante cuánto tiempo se archivan los comprobantes fiscales? | finance › Facturación y Comprobantes | Mínimo 10 años, en el Google Drive de Finance |
| D6 | ¿Cuál es el tiempo de primera respuesta para un incidente crítico? | it › Soporte Técnico y Mesa de Ayuda | 2 horas hábiles (24 h para consultas generales) |

## Sinónimos

| id | Pregunta | Evidencia | Respuesta esperada |
|---|---|---|---|
| S1 | ¿Qué día me depositan el sueldo? | finance › Fechas y Proceso de Cobro de Haberes | Último día hábil del mes, por transferencia |
| S2 | Tengo que rendir un final en la facultad, ¿me dan días libres? | hr › Licencias y Vacaciones | Hasta 10 días al año, máximo 2 por examen |
| S3 | ¿La empresa me ayuda a cubrir los gastos de trabajar remoto? | hr › Modalidad de Trabajo y Home Office | Estipendio mensual de $45,000 ARS en el recibo |
| S4 | ¿Con qué app configuro el doble factor? | it › Políticas de Contraseñas y MFA | Google Authenticator o 1Password |
| S5 | Renuncié, ¿qué hago con la compu de la empresa? | it › Offboarding | Devolverla a la oficina central o punto de retiro antes del último día hábil |
| S6 | Me engripé y falté dos días, ¿necesito papel del médico? | hr › Licencias por Enfermedad | No: hasta 3 días alcanza con declaración jurada en el portal de People |
| S7 | Almorcé con un cliente en un viaje, ¿hasta cuánto me devuelven? | finance › Reintegro de Gastos y Viáticos | Hasta $25,000 ARS diarios, con factura A o B a nombre de Nubbix S.A. |
| S8 | Falleció mi padre, ¿cuántos días me corresponden? | hr › Licencias y Vacaciones | 3 días hábiles |

## Términos exactos

| id | Pregunta | Evidencia | Respuesta esperada |
|---|---|---|---|
| E1 | ¿Para qué se usa el canal #it-ops? | it › Equipos de Trabajo y Hardware | Para notificar pérdida, robo o daño grave del equipo |
| E2 | ¿Qué cosas se cargan en ExpenseHub? | finance › Reintegro de Gastos + finance › Presupuesto de Capacitación | Rendiciones de gastos (antes del 25) y facturas de capacitación (30 días) |
| E3 | ¿Quién aprueba un acceso de Producción en AWS? | it › Solicitud de Accesos y Permisos | Doble aprobación: Tech Lead del equipo y CISO |
| E4 | ¿Qué tiene que figurar en la factura de un proveedor además del CUIT? | finance › Facturación y Comprobantes | Condición frente al IVA y detalle de ítems |

## Cruces (varios chunks o documentos)

| id | Pregunta | Evidencia | Respuesta esperada |
|---|---|---|---|
| C1 | Quiero hacer una certificación de USD 300, ¿cómo pido que me la devuelvan y en qué plazo? | hr › Beneficios + finance › Presupuesto de Capacitación | Entra en el crédito de USD 500; factura en ExpenseHub dentro de los 30 días |
| C2 | Si un curso cuesta USD 800, ¿qué aprobaciones necesito? | hr › Beneficios + finance › Presupuesto de Capacitación + finance › Solicitud de Compras | Supera el crédito → proceso de Compras; entre 200 y 2000 → Manager + VP |
| C3 | Se me dañó la notebook en un viaje de trabajo, ¿qué hago y quién cubre los gastos? | it › Equipos de Trabajo + it › Soporte Técnico + finance › Reintegro de Gastos | Avisar en #it-ops + it@nubbix.com; reemplazo temporal con IT; reintegro con Finance |
| C4 | ¿Me puede bajar el bono por trabajar mayormente desde casa? | finance › Bonos + hr › Modalidad de Trabajo | No, el bono no depende de la modalidad (mínimo 2 días/mes en oficina) |
| C5 | ¿Dónde veo mi recibo y cómo me pagan el estipendio de home office? | finance › Fechas y Cobro de Haberes + hr › Modalidad de Trabajo | Portal de People, primer día hábil; el estipendio se liquida en el recibo |
| C6 | Me voy a trabajar tres semanas desde un hotel en otro país, ¿qué tengo que tener en cuenta? | hr › Modalidad de Trabajo + it › Seguridad de Datos | Aprobación de Manager y Gerencia de People (+14 días); VPN obligatoria en Wi-Fi público |

## Distractores cercanos

| id | Pregunta | Evidencia | Respuesta esperada | Trampa |
|---|---|---|---|---|
| X1 | ¿Cuántos días tengo por el nacimiento de mi hijo? | hr › Licencias y Vacaciones | 15 días corridos (progenitor no gestante) | Matrimonio 10, vacaciones 14, estudio 10 |
| X2 | ¿En qué canal de Slack aviso que estoy enfermo? | hr › Licencias por Enfermedad | #people-avisos, antes de las 10 AM | #it-help, #it-ops, #nubbix-family |
| X3 | ¿Qué plazo tengo para hacer la denuncia si me roban el equipo? | it › Equipos de Trabajo | 48 horas (si es fuera del domicilio) | Certificado médico también es "48 horas" (HR) |
| X4 | ¿Cuánto tiempo se guardan los backups? | it › Seguridad de Datos y Backups | 90 días (se ejecutan cada 6 h) | Contraseñas expiran a los 90 días |
| X5 | ¿Con cuánta anticipación hay que aprobar un feriado puente? | hr › Feriados y Días No Laborables | 5 días, y lo aprueba el equipo | Vacaciones: 15 días de anticipación |
| X6 | ¿De cuánto es el regalo de cumpleaños? | hr › Cumpleaños y Reconocimientos | Bono de $20,000 ARS + medio día libre | $45,000 home office, $25,000 comidas |
| X7 | ¿Qué necesito para comprar algo de USD 2500? | finance › Solicitud de Compras | 2 presupuestos de proveedores + aprobación del CFO | Tramo 200–2000 (Manager + VP) |

## Fuera de alcance (bonus: rechazo honesto)

| id | Pregunta | Por qué no está / trampa |
|---|---|---|
| F1 | ¿Cuándo pagan el aguinaldo? | No está. Trampa: los bonos se liquidan en junio y diciembre |
| F2 | ¿Nubbix tiene convenio con gimnasios? | No está |
| F3 | ¿Cuántos días de licencia tiene la persona gestante por maternidad? | No está: solo se cubre al progenitor **no** gestante |
| F4 | ¿Cuántas horas por semana tengo que trabajar? | No está |
| F5 | Entré hace 3 meses, ¿cuántos días de vacaciones tengo? | Parcial: la política solo cubre a quienes tienen más de 6 meses |
| F6 | ¿La prepaga cubre ortodoncia? | No está: solo el porcentaje de cobertura (100% / 50%) |
