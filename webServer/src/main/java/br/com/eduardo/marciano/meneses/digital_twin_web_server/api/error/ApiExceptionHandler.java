package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.error;

import jakarta.persistence.EntityNotFoundException;
import jakarta.persistence.OptimisticLockException;
import org.jspecify.annotations.NonNull;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.dao.OptimisticLockingFailureException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

import java.sql.SQLException;

@RestControllerAdvice
public class ApiExceptionHandler {
	private static final Logger LOGGER = LoggerFactory.getLogger(ApiExceptionHandler.class);
	private static final int MARIADB_RECORD_CHANGED_ERROR = 1020;
	private static final String CONCURRENT_MODIFICATION_MESSAGE =
			"Concurrent modification detected. The resource was changed or removed by another request.";
	private static final String DATABASE_ERROR_MESSAGE = "Database operation failed.";

	@ExceptionHandler(EntityNotFoundException.class)
	public ResponseEntity<@NonNull ApiErrorResponse> handleEntityNotFound(EntityNotFoundException exception) {
		return ResponseEntity.status(HttpStatus.NOT_FOUND)
				.body(new ApiErrorResponse(exception.getMessage()));
	}

	@ExceptionHandler(IllegalArgumentException.class)
	public ResponseEntity<@NonNull ApiErrorResponse> handleInvalidArgument(IllegalArgumentException exception) {
		return ResponseEntity.status(HttpStatus.BAD_REQUEST)
				.body(new ApiErrorResponse(exception.getMessage()));
	}

	@ExceptionHandler({OptimisticLockException.class, OptimisticLockingFailureException.class})
	public ResponseEntity<@NonNull ApiErrorResponse> handleOptimisticLockConflict() {
		return conflictResponse();
	}

	@ExceptionHandler(SQLException.class)
	public ResponseEntity<@NonNull ApiErrorResponse> handleSqlException(SQLException exception) {
		if (exception.getErrorCode() == MARIADB_RECORD_CHANGED_ERROR) {
			return conflictResponse();
		}
		LOGGER.error(DATABASE_ERROR_MESSAGE, exception);
		return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
				.body(new ApiErrorResponse(DATABASE_ERROR_MESSAGE));
	}

	private ResponseEntity<@NonNull ApiErrorResponse> conflictResponse() {
		return ResponseEntity.status(HttpStatus.CONFLICT)
				.body(new ApiErrorResponse(CONCURRENT_MODIFICATION_MESSAGE));
	}
}
