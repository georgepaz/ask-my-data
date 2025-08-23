import os, base64, bcrypt, decimal, hashlib, json, requests, time, uuid
from flask import Flask, request, render_template, Response
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
# vector store used for all tenants
from langchain_community.vectorstores import FAISS
import pandas as pd
import mysql.connector
from mysql.connector import pooling
from sql_formatter.core import format_sql
from dotenv import load_dotenv

import ibm_db
import traceback  # si no está ya al principio

load_dotenv()

# initialization 

WML_SERVER_URL=os.getenv("WML_SERVER_URL", default="https://us-south.ml.cloud.ibm.com")

# embedding model used for all tenants
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

# For LLM call
SERVER_URL = os.getenv('SERVER_URL')
FOUNDATION_MODELS_URL = os.getenv('FOUNDATION_MODELS_URL')
WATSONX_PROJECT_ID = os.getenv('WATSONX_PROJECT_ID')
API_KEY = os.getenv("WATSONX_API_KEY", default="")
HEADERS = {
        'accept': 'application/json',
        'content-type': 'application/json',
        'Authorization': 'Bearer {}'.format(API_KEY)
    }

APIAUTHCODE = os.getenv('APIAUTHCODE', default="wv29efrtsx95")

# env variable for watson assistant
WAINTEGRATIONID = os.getenv("WAINTEGRATIONID")
WAREGION = os.getenv("WAREGION")
WASERVICEINSTANCEID = os.getenv("WASERVICEINSTANCEID")

# Disable file hash checking. Allow any file to be uploaded.
FILE_LOCK_ENABLED = eval(os.getenv("FILE_LOCK_ENABLED", default="True"))

# per tenant data related to the vector index retrieval
stores = {} 	# vector index
retrievers = {}
chains = {}
chat_sessions = {}
users_data = {}
text_converted = {}
# the time when a vector store with a specific id was loaded so that it can cleared after a time limit
load_times = {}
current_label = {}
file_type = {}

# default prompts
all_prompts = ["label_classifier", "summarisation", "rag", "PII_extraction", "extraction", "generation", "code_gen", "classification"]

for i in all_prompts:
	with open('prompts/{}_prompt.txt'.format(i), 'r') as sample_prompt_f:
		users_data["default_{}_prompt".format(i)] = sample_prompt_f.read()

with open('payload/rag.json') as payload_f:
	payload_f_json = json.load(payload_f)
model_id = payload_f_json["model_id"]
decoding_method=payload_f_json["parameters"]["decoding_method"]
maximum_new_tokens = payload_f_json["parameters"]["max_new_tokens"]
minimum_new_tokens = payload_f_json["parameters"]["min_new_tokens"]
repetition_penalty = payload_f_json["parameters"]["repetition_penalty"]
stop_sequences = payload_f_json["parameters"]["stop_sequences"]
temperature = 0.5
top_k=50
top_p=0.5

rag_params = {
        GenParams.DECODING_METHOD:decoding_method,
        GenParams.MAX_NEW_TOKENS: maximum_new_tokens,
        GenParams.MIN_NEW_TOKENS: minimum_new_tokens,
        GenParams.TEMPERATURE: temperature,
        GenParams.TOP_K: top_k,
        GenParams.TOP_P: top_p,
        GenParams.REPETITION_PENALTY: repetition_penalty,
    }

model = Model(
    model_id=model_id,
    credentials={
        "apikey": API_KEY,
        "url": WML_SERVER_URL
    },
    project_id=WATSONX_PROJECT_ID,
    params=rag_params
    )
if(len(stop_sequences)>0):
	rag_params[GenParams.STOP_SEQUENCES] = stop_sequences


# API calls with tenant context

app = Flask(__name__)

# To store the hashes of the default files
def hash_file(fileName):
        h = hashlib.sha1()
        with open(fileName, "rb") as file:
                # Use file.read() to read the size of file
                # and read the file in small chunks
                # because we cannot read the large files.
                chunk = 0
                while chunk != b'':
                        chunk = file.read(1024)
                        h.update(chunk)
        # hexdigest() is of 160 bits
        return h.hexdigest()

default_pdf_hash = hash_file('static/default-files/resume-sample.pdf')
default_csv_hash = hash_file('static/default-files/hrdata.csv')

#conn_str='database=bludb;hostname=b70af05b-76e4-4bca-a1f5-23dbb4c6a74e.c1ogj3sd0tgtu0lqde00.databases.appdomain.cloud;port=32716;protocol=tcpip;uid=wsz74808;pwd=ZI3ddjEOJWH6fC91;Security=SSL'
conn_str='database=bludb;hostname=54a2f15b-5c0f-46df-8954-7e38e612c2bd.c1ogj3sd0tgtu0lqde00.databases.appdomain.cloud;port=32733;protocol=tcpip;uid=wwm04176;pwd=gkMeVxLiBCKGRM1i;Security=SSL'

def getDBConnection():
	try:
		print('getting db connection')
		ibm_db_conn = ibm_db.connect(conn_str,'','')
		print('db connection successful.')
		return ibm_db_conn
	except Exception as err:
		print(f"Error while acquiring connection: {err}")


def executeSQLQuery(query):
	stopwords = [ "create", "drop", "alter", "truncate", "comment", "rename", "insert", "update", "delete", "lock",
		"call", "explain plan", "grant", "revoke", "commit", "rollback", "savepoint", "function", "procedure", "trigger"
	]
	for stopword in stopwords:
		query = query.replace(stopword, "")
	query = query.replace(";", "")
	print("query to execute:", query)

	db_cnx = None

	try:
		db_cnx = getDBConnection()
		stmt = ibm_db.exec_immediate(db_cnx, query)
		
		# Intentar recuperar datos si los hay
		rows = []
		try:
			result = ibm_db.fetch_assoc(stmt)
			while result:
				rows.append(result)
				result = ibm_db.fetch_assoc(stmt)
			return rows
		except:
			# No hay datos que recuperar (por ejemplo, en DROP TABLE)
			print("Query executed successfully (no data to fetch).")
			return "Query executed successfully."

	except Exception as err:
		print("❌ Error while executing query:")
		traceback.print_exc()  # ⬅ Esto te mostrará el error real con línea, tipo y mensaje
		return f"Query execution failed: {err}"
	
	finally:
		if db_cnx:
			ibm_db.close(db_cnx)
			print("Found an open db_cnx. Closed.")
			
def createSQLPrompt(tablename, attributes_raw, id):
    prompt = (
        "Instrucción: Eres un desarrollador que escribe consultas SQL a partir de preguntas en lenguaje natural. "
        "La base de datos contiene una tabla. El esquema de la tabla con la descripción de los atributos se proporciona a continuación. "
        "Escribe la consulta SQL correspondiente a la pregunta en lenguaje natural.\n\n"
        "IMPORTANTE:\n"
        "- Si la pregunta menciona una fecha, mes o periodo (por ejemplo: 'en mayo', 'el 10 de junio', 'entre el 5 y el 15 de abril'), entonces aplica un filtro en la columna `fecha_creacion` usando `BETWEEN`, `=` o `MONTH(...)` según el caso.\n"
        "- Si NO se menciona ninguna fecha, aplica la consulta sobre toda la tabla sin filtros de tiempo.\n"
        "- Usa los nombres exactos de columnas y valores.\n"
        "- Los valores tipo texto deben ir entre comillas simples y en mayúsculas.\n"
        "- Para campos con valores booleanos ('TRUE' o 'FALSE'), usa LOWER(nombre_columna) = 'true'.\n"
        "- Usa alias claros con AS.\n"
        "- Las fechas están en formato 'YYYY-MM-DD'.\n"
        "- Sigue siempre el mismo formato SQL mostrado en los ejemplos.\n"
        "- Si la pregunta hace referencia a una campaña o evento (por ejemplo: 'venta nocturna de liverpool para mamá'), entonces aplica el filtro de fechas en la columna `FECHA_CREACION`, no en `FECHA_ENTREGA`.\n"
        "- Si la pregunta menciona un nombre común de usuario (por ejemplo: 'PAO', 'scheduler', etc.), utiliza el valor real correspondiente en la columna `LAST_USER` con base en las siguientes equivalencias:\n"
        "  * PAO → omsrestuser\n"
        "  * backorder → EPLBTBOSchAgent\n"
        "  * scheduler → EPLSchBTOrderAgent\n"
        "  * cambio de dirección → EPLUpdateAddressIntegServer\n"
        "  * soporte → users\n"
        "  * sin usuario asignado → NULL\n\n"
        f"Nombre de la tabla: {tablename}\n"
        "Esquema de la tabla:\n"
        "Nombre de columna # Significado"
    )

    for attr in attributes_raw:
        parts = attr.split('#')
        if len(parts) == 3:
            colname = parts[0].strip()
            coldesc = parts[2].strip()
            prompt += f"\n{colname} # {coldesc}"

    prompt += (
        "\n\nReferencia de condiciones SQL comunes:\n"
        "| Concepto | Condición SQL |\n"
        "|--------------------------|--------------------------------------------------------------------------|\n"
        "| Entregado | status = 3700.7777 |\n"
        "| Cancelado | status IN (9000, 9000.01, 9000.02, 9000.03, 9000.04) |\n"
        "| Entregado antes | status = 3700.7777 AND LOWER(FECHA_ANTES) = 'true' |\n"
        "| Entregado después | status = 3700.7777 AND LOWER(FECHA_DESPUES) = 'true' |\n"
        "| Entregado a tiempo | status = 3700.7777 AND EDD1 = FECHA_ENTREGA |\n"
        "| Fecha exacta | status = 3700.7777 AND LOWER(FECHA_EXACTA) = 'true' |\n"
        "| Pendiente de entrega | status NOT IN (3700.7777, 9000, 9000.01, 9000.02, 9000.03, 9000.04) |\n"
        "| Fecha ticket nula | EDD1 IS NULL |\n"
        "| BACKORDER | PRODUCT_AVAILABILITY_DATE IS NULL |\n"
        "| Reprogramado | LOWER(REESCHEDULE) = 'true' |\n"
        "| En pausa | LOWER(EXTN_PAUSE_FOR_RDD_ADD) = 'Y' |\n"
        "| Ya no están en pausa | LOWER(EXTN_PAUSE_FOR_RDD_ADD) = 'N' |\n"
        "| Nunca se ha pausado | LOWER(EXTN_PAUSE_FOR_RDD_ADD) IS NULL |\n"
        "| Canal APP | LOWER(ENTRY_TYPE) = 'app' |\n"
        "| Agrupar por canal | GROUP BY ENTRY_TYPE |\n"
        "| Órdenes de venta nocturna para mamá | FECHA_CREACION BETWEEN '2025-05-10' AND '2025-05-12' |"
    )

    examples = [
        {
            "input": "¿Cuántas órdenes han sido entregadas?",
            "output": f"SELECT COUNT(*) AS pedidos_entregados FROM liverpool WHERE status = 3700.7777;"
        },
        {
            "input": "¿Cuántas órdenes fueron canceladas?",
            "output": f"SELECT COUNT(*) AS pedidos_cancelados FROM liverpool WHERE status IN (9000, 9000.01, 9000.02, 9000.03, 9000.04);"
        },
        {
            "input": "¿Cuántas órdenes se reprogramaron?",
            "output": f"SELECT COUNT(*) AS ordenes_reprogramadas FROM liverpool WHERE LOWER(REESCHEDULE) = 'true';"
        },
        {
            "input": "¿Cuántas órdenes se entregaron en el mes de mayo?",
            "output": "SELECT COUNT(*) AS pedidos_entregados_mes_mayo FROM liverpool WHERE MONTH(fecha_entrega) = 5 AND status = 3700.7777;"
        },
        {
            "input": "¿Cuántas órdenes fueron generadas entre el 15 de abril y el 15 de mayo?",
            "output": "SELECT COUNT(*) AS #ordenes_generadas_periodo FROM liverpool WHERE FECHA_CREACION BETWEEN '2025-04-15' AND '2025-05-15';"
        },
        {
            "input": "¿Cuántas órdenes fueron entregadas entre el 12 de abril y el 15 de abril?",
            "output": "SELECT COUNT(*) AS #ordenes_entregadas_periodo FROM liverpool WHERE FECHA_CREACION BETWEEN '2025-04-12' AND '2025-04-15' AND status = 3700.7777;"
        },
        {
            "input": "¿Qué porcentaje de las órdenes se entregaron entre el 10 de mayo y el 20 de mayo?",
            "output": "SELECT DECIMAL(100.0 * COUNT(CASE WHEN status = 3700.7777 THEN 1 END) / COUNT(*), 5, 2) AS porcentaje_entregadas_periodo FROM liverpool WHERE FECHA_CREACION BETWEEN '2025-05-10' AND '2025-05-20';"
        },
        {
            "input": "¿Cuántas órdenes fueron entregadas antes de tiempo entre el 10 de abril y el 20 de abril?",
            "output": "SELECT COUNT(*) AS #entregadas_antes_tiempo_periodo FROM liverpool WHERE status = 3700.7777 AND LOWER(FECHA_ANTES) = 'true' AND FECHA_CREACION BETWEEN '2024-04-10' AND '2024-04-20';"
        },
        {
            "input": "¿Cuántas órdenes fueron creadas por el canal de venta APP?",
            "output": "SELECT ENTRY_TYPE AS canal_venta, COUNT(*) AS total_ordenes FROM liverpool WHERE LOWER(ENTRY_TYPE) = 'APP' GROUP BY ENTRY_TYPE;"
        },
        {
            "input": "¿Cuántas órdenes han sido entregadas de las vendidas en la venta nocturna de liverpool para mamá?",
            "output": "SELECT COUNT(*) AS pedidos_entregados FROM liverpool WHERE FECHA_CREACION BETWEEN '2025-05-10' AND '2025-05-12' AND status = 3700.7777;"
        },
        {
            "input": "¿La orden número 123ABC fue reprogramada?",
            "output": "SELECT ORDER_NO, LOWER(REESCHEDULE) = 'true' AS tiene_reschedule FROM liverpool WHERE ORDER_NO = '123ABC';"
        },
        {
            "input": "¿Quién fue el último usuario que modificó la orden número 123ABC?",
            "output": "SELECT ORDER_NO, LAST_USER AS ultimo_usuario FROM liverpool WHERE ORDER_NO = '123ABC';"
        },
        {
            "input": "¿Cuántas ordenes fueron modificadas por el agente PAO o omsrestuser?",
            "output": "SELECT COUNT(*) AS modificadas_PAO FROM liverpool WHERE lower(LAST_USER) = 'omsrestuser';"
        },
		{
            "input": "¿Cuántas ordenes fueron modificadas por el agente backorder o EPLBTBOSchAgent?",
            "output": "SELECT COUNT(*) AS modificadas_backorder FROM liverpool WHERE lower(LAST_USER) = 'EPLBTBOSchAgent';"
        },
		{
            "input": "¿Cuántas ordenes fueron modificadas por el agente soporte?",
            "output": "SELECT COUNT(*) FROM liverpool AS modificadas_soporte WHERE LOWER(LAST_USER) NOT IN ('omsrestuser', 'EPLBTBOSchAgent', 'EPLSchBTOrderAgent', 'EPLUpdateAddressIntegServer') AND LAST_USER IS NOT NULL;"
        },
		{
            "input": "¿Cuántas ordenes han sido reprogramadas por el agente PAO?",
            "output": "SELECT COUNT(*) AS ordenes_reprogramadas FROM liverpool WHERE LOWER(REESCHEDULE) = 'true' AND lower(LAST_USER) = 'omsrestuser';"
        },
		{
			"input": "¿Qué porcentaje del total de órdenes reprogramadas en abril fueron reprogramadas por el agente PAO?",
			"output": "SELECT DECIMAL(100.0 * COUNT(CASE WHEN LOWER(reeschedule) = 'true' AND LOWER(LAST_USER) = 'omsrestuser' AND MONTH(fecha_creacion) = 4 THEN 1 END) / COUNT(CASE WHEN LOWER(reeschedule) = 'true' AND MONTH(fecha_creacion) = 4 THEN 1 END), 5, 2) AS porcentaje_reprogramadas_pao FROM liverpool;"
		},
		{
			"input": "cuántas de las ordenes con reprogramacion y sin edd que han sido entregadas y han tenido reservacion?",
			"output": "SELECT COUNT(*) FROM LIVERPOOL WHERE RESERVATION_ID IS NOT NULL AND RESCHEDULE = 'TRUE' AND EDD1 IS NULL AND STATUS = 3700.7777;"
		},
		{
			"input": "cuántas ordenes han sido entregadas en el mes de Mayo donde la fecha creacion sea mayor a la fecha de estimada de entrega?",
			"output": "SELECT COUNT(*) FROM LIVERPOOL WHERE STATUS = 3700.7777 AND MONTH(fecha_creacion) = 5 AND MONTH(fecha_creacion) > MONTH(edd1);"
		},
		{
			"input": "cuál es la primer fecha de reprogramación de la orden 123ABC?",
			"output": "SELECT ORDER_NO, LOWER(RESCHEDULE) = 'true' AS is_rescheduled, FIRST_DATE, ITEM_ID FROM LIVERPOOL WHERE ORDER_NO = '123ABC';"
		},
		{
			"input": "cuál es el usuario que reprogramó la orden 123ABC?",
			"output": "SELECT ORDER_NO, LOWER(RESCHEDULE) = 'true' AS is_rescheduled, FIRST_DATE, ITEM_ID, LAST_USER FROM LIVERPOOL WHERE ORDER_NO = '123ABC';"
		},
		{
			"input": "Cuáles son los números de orden y su identificador del producto, que tienen fecha estimada de entrega menor al mes de mayo?",
			"output": "select order_no, item_id from liverpool where month(edd1) < 5"
		}
    ]

    for ex in examples:
        prompt += f"\n\nEntrada:\n{ex['input']}\n\nSalida:\n{ex['output']}"

    users_data[id]["sql_gen"]["prompt"] = prompt


def fireSqlAndCreateTable(llm_result, user_question):
	query_result = executeSQLQuery(llm_result)
	print("Query result: ", query_result)

	htmltable = ""
	nl_answer = ""

	# Si hay resultados
	if isinstance(query_result, list) and len(query_result) > 0:
		row = query_result[0]
		val = list(row.values())[0]
		nl_answer = f"<br><strong>Respuesta:</strong> {user_question.strip().capitalize()} → <em>{val}</em><br/><br/>"

		# Construir tabla
		htmltable = "<table>"
		headers = row.keys()
		htmlheadtr = "<tr>"
		for heading in headers:
			htmlheadtr += f"<td style='border: 1px solid black; padding:0.3rem; text-align: center;'><strong>{heading}</strong></td>"
		htmlheadtr += "</tr>"
		htmltable += htmlheadtr

		for row in query_result:
			htmltr = "<tr>"
			for i in row.values():
				if isinstance(i, (decimal.Decimal, float)):
					i = float(i)
					if i % 1 == 0:
						i = int(i)
					i = round(i, 2)
				htmltd = f"<td style='border: 1px solid black; padding:0.3rem; text-align: center;'>{i}</td>"
				htmltr += htmltd
			htmltr += "</tr>"
			htmltable += htmltr
		htmltable += "</table><br/>"

	elif isinstance(llm_result, str) and len(query_result) > 0:
		htmltable = query_result
	else:
		htmltable = "No results found<br/>"

	# Agregar SQL usado al final
	sql_section = f"<br/><br/><strong>Consulta ejecutada:</strong><br/><code>{llm_result}</code>"

	print("fireSqlAndCreateTable completed")
	return nl_answer + htmltable + sql_section


# set default prompts to user id
def setDefaultPrompts(id):
	if id not in users_data:
		users_data[id] = dict(
					label_classifier={"prompt":users_data["default_label_classifier_prompt"]},
					rag={"prompt":users_data["default_rag_prompt"]},
					summarisation={"prompt":users_data["default_summarisation_prompt"]},
					PII_extraction={"prompt":users_data["default_PII_extraction_prompt"]},
					extraction={"prompt":users_data["default_extraction_prompt"]},
					generation={"prompt":users_data["default_generation_prompt"]},
					code_gen={"prompt":users_data["default_code_gen_prompt"]},
					classification={"prompt":users_data["default_classification_prompt"]}
				)
	dict_keys = users_data[id].keys()
	for ai_task in dict_keys:
		with open('payload/{}.json'.format(ai_task)) as payload_f:
				payload_f_json = json.load(payload_f)
		users_data[id][ai_task]["model_id"] = payload_f_json["model_id"]
		users_data[id][ai_task]["max_new_tokens"] = payload_f_json["parameters"]["max_new_tokens"]
		users_data[id][ai_task]["stop_sequences"] = payload_f_json["parameters"]["stop_sequences"]


# Get IBM access token and return headers
def get_header_with_access_tkn(access_token):
    headers_with_access_tkn = HEADERS.copy()
    headers_with_access_tkn['Authorization'] = 'Bearer {}'.format(access_token)
    return headers_with_access_tkn

# llm call to identify type of question asked
def find_label(text, id):
	authenticator = IAMAuthenticator(API_KEY)
	access_token = authenticator.token_manager.get_token()
	with open('payload/label_classifier.json') as payload_f:
		payload_f_json = json.load(payload_f)
	payload_f_json['project_id'] = WATSONX_PROJECT_ID
	payload_f_json['input'] = users_data[id]["label_classifier"]["prompt"]+text+"\nOutput:"
	response_llm = requests.post(SERVER_URL, headers=get_header_with_access_tkn(access_token), data=json.dumps(payload_f_json))
	response_llm_json = response_llm.json()
	print(response_llm_json)
	return response_llm_json['results'][0]['generated_text']

# call to rag
def answer_from_rag(id, q):
	q = q + ". Answer the question only from the given context."
	chain = chains[id]
	chat_history = chat_sessions[id]
	try:
		r = chain({"question": q, "chat_history": chat_history})
	except Exception as e:
		print("Error generated : ",e)
	# chat_sessions[id] = [(q, r['answer'])]
	answer = "<html><b>Question:</b>" + q + "<br><br>" + r['answer'] + "</html>"
	print("answer", answer)
	return r

# llm call
def llm_call(id,q,type):
	custom_example=False
	with open('payload/{}.json'.format(type)) as payload_f:
		payload_f_json = json.load(payload_f)
	authenticator = IAMAuthenticator(API_KEY)
	access_token = authenticator.token_manager.get_token()
	prompt_file = users_data[id][type]["prompt"]
	
	if(prompt_file.count("Input:") != prompt_file.count("Output:")):
		return "Input and Output must be in pair"
	
	li1 = prompt_file.split("Instrucción:")
	li2 = li1[1].split("Input:")
	instruction = li2[0].strip()
	
	if(len(li2)>1 and "Output:" in li2[1]):
		li3 = li2[1].split("Output:")
		# checking if inout or output is not empty or if there are more than 1 input output pairs
		if(li3[0].strip()!="" or li3[1].strip()!="" or prompt_file.count("Input:")>1):
			custom_example=True
	
	input_prompt = instruction if len(instruction)!=0 else q
	#print("Input_prompt : ",input_prompt)
	payload_f_json["project_id"] = WATSONX_PROJECT_ID
	payload_f_json["model_id"] = users_data[id][type]["model_id"]
	payload_f_json["parameters"]["max_new_tokens"] = int(users_data[id][type]["max_new_tokens"])
	payload_f_json["parameters"]["stop_sequences"] = users_data[id][type]["stop_sequences"]
	if(custom_example==False):
		payload_f_json["input"] = input_prompt+"\n\nInput:\n"+(text_converted[id] if (type!="sql_gen") else q)+"\n\nOutput:\n"
	else:
		payload_f_json["input"] = input_prompt+"\n\n"+prompt_file[prompt_file.find('Input:'):]+"\n\nInput:\n"+(text_converted[id] if (type!="sql_gen") else q)+"\n\nOutput:\n"
	
	print("Payload input : ",payload_f_json)
	response_llm = requests.post(SERVER_URL, headers=get_header_with_access_tkn(access_token), data=json.dumps(payload_f_json))
	response_llm_json = response_llm.json()
	stop_sequences = users_data[id][type]["stop_sequences"]
	try:
		res = response_llm_json['results'][0]['generated_text']
	except (KeyError, IndexError) as e:
		print("❌ Error extracting LLM result:", e)
		return f"LLM response format error: {e}"

	for word in stop_sequences:
		res=res.lower().replace(word.lower(), "").strip()
	return res

# Server the webapp on / endpoint
@app.route('/')
def serve_index_page():
	return render_template('index.html', wa_integration_id=WAINTEGRATIONID, wa_region=WAREGION, wa_service_instance_id=WASERVICEINSTANCEID, api_a_code=APIAUTHCODE)


@app.route('/verify_user', methods=["POST"])
def verify_user():
	data = request.json
	email = data["email"]
	id = email.split("@")[0]

	verified = True

	if verified:
		# Inicializar todos los prompts (rag, generation, etc.)
		setDefaultPrompts(id)

		# Inicializar el modo sql_gen con configuración vacía de prompt (se completará al conectar tabla)
		with open('payload/sql_gen.json') as payload_f:
			payload_f_json = json.load(payload_f)

		users_data[id]["sql_gen"] = {
			"prompt": "",
			"model_id": payload_f_json["model_id"],
			"max_new_tokens": payload_f_json["parameters"]["max_new_tokens"],
			"stop_sequences": payload_f_json["parameters"]["stop_sequences"]
		}

	response_data = {
		"status": "verified" if verified else "not verified",
		"doc_status": "not_applicable",  # Ya no usamos archivos
		"file_types": []  # También eliminado
	}
	return response_data


@app.route('/connect/<id>/<tablename>', methods=["POST"])
def connect_table(id, tablename):
	try:
		# 1. Leer columnas desde DB2 (solo una fila para obtener nombres)
		query = f"SELECT * FROM {tablename} FETCH FIRST 1 ROWS ONLY"
		rows = executeSQLQuery(query)

		if not rows:
			return {"ok": False, "errMsg": f"No data found in table {tablename}"}

		column_names = list(rows[0].keys())

		# 2. Leer descripciones desde JSON externo
		metadata_path = f"payload/j_column_metadata_{tablename.lower()}_ESP.json"
		print(metadata_path)
		if os.path.exists(metadata_path):
			with open(metadata_path) as meta_f:
				column_descriptions = json.load(meta_f)
		else:
			column_descriptions = {}

		# 3. Validar que estén todas las columnas descritas
		missing_cols = [col for col in column_names if col not in column_descriptions]
		if missing_cols:
			return {"ok": False, "errMsg": f"Faltan descripciones para columnas: {missing_cols}"}

		# 4. Crear atributos con formato col#tipo#descripción
		attributes = [f"{col}#string#{column_descriptions[col]}" for col in column_names]

		# 5. Crear el prompt para sql_gen
		createSQLPrompt(tablename, attributes, id)

		# 6. Marcar como activo
		current_label[id] = "sql_gen"
		stores[id] = "db2_table"

		return {"ok": True, "msg": f"Conectado a la tabla {tablename} con prompt generado correctamente."}
	except Exception as e:
		import traceback
		traceback.print_exc()
		return {"ok": False, "errMsg": str(e)}


# Fetch user specific prompt
@app.route('/get-prompt/<id>/<ai_task>')
def get_prompt(id, ai_task):
	try:
		type = current_label[id] if ai_task=="none" else ai_task
		return {"data":users_data[id][type],"type": type, "ok":True}
		# return {"prompt":users_data[id][type]["prompt"],"model_id":users_data[id][type]["model_id"],"max_new_tokens":users_data[id][type]["max_new_tokens"], "stop_sequences": users_data[id][type]["stop_sequences"],"type": type, "ok":True}
	except:
		return {"data":"No data available", "type": type, "ok":True}

# Update/Set prompt in the user's data 
@app.route('/update-prompt/<id>', methods=["PUT"])
def update_prompt(id):
	data = request.json
	type = data["ai_task"]  #current_label[id]
	users_data[id][type]["prompt"] = data["new_prompt"]
	users_data[id][type]["model_id"] = data["model_id"]
	users_data[id][type]["max_new_tokens"] = int(data["max_new_tokens"])
	users_data[id][type]["stop_sequences"] = data["stop_sequences"]

	if(type=="rag"):
		rag_params[GenParams.MAX_NEW_TOKENS] = int(data["max_new_tokens"])
		if(len(data["stop_sequences"])>0):
			rag_params[GenParams.STOP_SEQUENCES] = data["stop_sequences"]

		model = Model(
			model_id=data["model_id"],
			credentials={
				"apikey": API_KEY,
				"url": WML_SERVER_URL
			},
			project_id=WATSONX_PROJECT_ID,
			params=rag_params
		)

		ll_prompt = PromptTemplate(template=data["new_prompt"], input_variables=["context", "question"])
		chains[id] = ConversationalRetrievalChain.from_llm(model.to_langchain(), retrievers[id], combine_docs_chain_kwargs={"prompt": ll_prompt}, return_source_documents=True)
		
	
	return {"resp":"Prompt updated", "ok":True}


@app.route('/query', methods=["POST"])
def get_answer():
	try:
		data = request.json
		id, question, question_type = data["userId"], data["question"], data["question_type"]
		print(f"📥 ID: {id}, Question: {question}, Type: {question_type}")

		# ❌ Ignorar mensajes automáticos que no son preguntas reales
		if any(trigger in question.lower() for trigger in [
			"✅ connected to table",
			"you can now ask questions",
			"sample questions",
			"getting answer"
		]):
			print("⛔️ Ignorado: mensaje automático no procesado como pregunta.")
			return {"ok": False, "ans": "Message ignored (system message)", "source": None}

		# 🧠 Clasificación del tipo de pregunta
		# label = find_label(question, id).replace("label:", "").strip().replace(" ", "_")

		# 🚫 Forzar que nunca sea "rag"
		# if label == "rag":
		#	label = "sql_gen"
		label = "sql_gen"
		current_label[id] = label
		print("🔍 Pregunta identificada como:", label)

		# ✅ Si es pregunta tipo SQL, generar query y ejecutar
		if label == "sql_gen" and "sql_gen" in users_data[id]:
			llm_query = llm_call(id, question, "sql_gen")
			print("🧠 Generated SQL query:", llm_query)
			htmltable = fireSqlAndCreateTable(llm_query, question)
			return {
				"ok": True,
				"ans": htmltable,
				"source": format_sql(llm_query) if len(llm_query) > 0 else ""
			}

		# 🧠 Para otros labels distintos a SQL
		source_document = ""
		if label == "rag":
			answer = "❌ RAG no está habilitado para esta sesión. Solo se permiten preguntas sobre datos estructurados (SQL)."
		else:
			answer = llm_call(id, question, label)

		return {"ok": True, "ans": answer, "source": source_document}

	except Exception as error:
		traceback.print_exc()
		return {"ok": False, "ans": str(error), "source": None}

	
# Get all models avaialble in watsonx GA - dallas.
@app.route('/models-list', methods=["GET"])
def get_foundation_models():
	# Authorize request
	auth_code = request.headers.get('APIAUTHCODE')
	if(not isVerified(auth_code)):
		return Response("Forbidden", status=403)

	response = requests.get(FOUNDATION_MODELS_URL)
	models_dict = response.json()
	models = map(lambda r: dict(id=r["model_id"], label=r["label"]) ,models_dict["resources"])
	return list(models)

# Dummy endpoint to verify in-memory data
@app.route('/check-data/<id>')
def get_data(id):
	return dict(users_data = users_data, file_type=file_type, chains = list(chains.keys()), stores = list(stores.keys()))

def isVerified(auth_code):
    return auth_code==APIAUTHCODE

if __name__ == '__main__':
	SERVICE_PORT = os.getenv("SERVICE_PORT", default="8050")
	DEBUG_MODE = eval(os.getenv("DEBUG_MODE", default="False"))
	app.run(port=SERVICE_PORT, debug=DEBUG_MODE)