# Criterios de la oficina para pasar un boceto a limpio

Fuente: cómo trabajamos en la oficina técnica. Lo escribí al empezar el proyecto para que el agente siga las mismas reglas que una persona.

## El orden del plano

De arriba abajo: acometida, IGA, diferenciales en fila y, debajo de cada uno, sus magnetotérmicos de izquierda a derecha con el rótulo en vertical. Los circuitos de un mismo diferencial se ordenan: alumbrado, emergencias, enchufes, telecomunicaciones y por último fuerza y reservas.

## Rótulos

El rótulo dice qué alimenta el circuito, con las palabras que ya usamos en otros planos: "Alumbrado Escalera", "Alumb. Portal", "Emergencias", "Enchufes", "T.V.", "Telefonillo", "Ascensor", "Extracción", "Reserva". Se aceptan las abreviaturas de siempre (Alumb., Alumbr., Emerg., Esc., U.V. de usos varios, Asc.). Lo que no se hace es inventar un rótulo: si el boceto pone algo que no se entiende, se pregunta al técnico.

## Sensibilidades y calibres de siempre

Alumbrado y emergencias: 2x10 A con diferencial de 30 mA. Enchufes: 2x16 A con 30 mA. Telefonillo, T.V. y RITI: 2x10 A con 30 mA. Motores (ascensor, extracción, bombas, grupo de presión): de 4 polos, 4x16 a 4x32 A, con diferencial de 300 o 500 mA. Líneas a otros cuadros: con 300 o 500 mA. Solo usamos sensibilidades de 30, 300 y 500 mA.

## Reservas

Es normal dejar uno o dos circuitos de "Reserva" en los cuadros de comunes y generales. En el archivo hay 58 reservas, la mayoría de 2x10 A con 30 mA.

## Qué es un error y qué es un aviso

Error (no se puede pasar a plano): un circuito más grande que su diferencial, un circuito de 4 polos en un diferencial de 2, una sensibilidad que no existe, enchufes con diferencial de 300 mA, un circuito sin diferencial, o un IGA de 2 polos con circuitos de 4. Aviso (se pregunta pero se puede guardar): algo que no se suele hacer así en el archivo, un rótulo nuevo, un IGA que se aleja mucho de lo normal para lo que cuelga del cuadro, o un circuito que está en todos los cuadros parecidos y en este no.
