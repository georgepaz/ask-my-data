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

conn_str='database=bludb;hostname=b70af05b-76e4-4bca-a1f5-23dbb4c6a74e.c1ogj3sd0tgtu0lqde00.databases.appdomain.cloud;port=32716;protocol=tcpip;uid=wsz74808;pwd=ZI3ddjEOJWH6fC91;Security=SSL'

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
			

def createSQLPrompt(tablename, attributes, id):

	prompt = (
		"Instrucción: Eres un desarrollador que escribe consultas SQL a partir de preguntas en lenguaje natural. "
		"La base de datos contiene una tabla. El esquema de la tabla con la descripción de los atributos se proporciona a continuación. "
		"Escribe la consulta SQL correspondiente a la pregunta en lenguaje natural.\n\n"
		"IMPORTANTE:\n"
		"- Sigue siempre el mismo formato SQL que se muestra en los ejemplos siguientes.\n"
		"- Usa exactamente los nombres de columnas y formatos de valores como se muestra.\n"
		"- Todos los valores de tipo texto (incluidos 'TRUE' y 'FALSE') deben ir entre comillas simples y en MAYÚSCULAS, ya que son campos tipo VARCHAR en esta base de datos.\n"
		"- ⚠️ NO USES true ni false sin comillas. Usa 'TRUE' o 'FALSE' como texto, o la consulta será inválida.\n"
		"- Usa siempre alias descriptivos para las columnas de salida utilizando la palabra clave AS (por ejemplo, AS NoLiverpoolOrders).\n"
		"- Las respuestas que no sigan estas reglas de formato serán consideradas inválidas.\n\n"
		"Sigue estas notas específicas para la tabla:\n"
		"- Las fechas se almacenan en formato 'YYYY-MM-DD', a menos que se indique lo contrario.\n\n"
		f"Nombre de la tabla en la base de datos: {tablename}\n"
		"Esquema de la tabla:\n"
		"Nombre de columna # Significado"
	)

    for col in attributes:
        fields = col.split('#')
        colname = fields[0].strip()
        coldesc = fields[2].strip()
        prompt += f"\n{colname} # {coldesc}"

    examples = [
        {
            "input": "¿Cuántos pedidos se crearon el 16 de abril de 2025?",
            "output": f"SELECT COUNT(*) AS #Pedidos_2025_04_16 FROM {tablename} WHERE order_header_key = '2025-04-16';"
        },
        {
            "input": "¿Cuántos pedidos son de inventario futuro?",
            "output": f"SELECT COUNT(*) AS #Pedidos_Futuros FROM {tablename} WHERE LOWER(future) = 'TRUE';"
        },
        {
            "input": "¿Cuántos pedidos están disponibles en el almacén?",
            "output": f"SELECT COUNT(*) AS #Pedidos_En_Almacen FROM {tablename} WHERE LOWER(on_hand) = 'TRUE';"
        },
        {
            "input": "¿Cuántos pedidos provinieron de Liverpool?",
            "output": f"SELECT COUNT(*) AS #Pedidos_Liverpool FROM ariana WHERE LOWER(enterprise_key) = 'LIVERPOOL';"
        },
        {
            "input": "Lista todos los códigos de estado distintos usados en la tabla.",
            "output": f"SELECT DISTINCT status FROM {tablename};"
        },
        {
            "input": "¿Cuál es el tiempo promedio de entrega en días?",
            "output": f"SELECT AVG(delivery_days) AS Promedio_Dias_Entrega FROM {tablename};"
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
		metadata_path = f"payload/column_metadata_{tablename.lower()}_ESP.json"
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
		label = find_label(question, id).replace("label:", "").strip().replace(" ", "_")

		# 🚫 Forzar que nunca sea "rag"
		if label == "rag":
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