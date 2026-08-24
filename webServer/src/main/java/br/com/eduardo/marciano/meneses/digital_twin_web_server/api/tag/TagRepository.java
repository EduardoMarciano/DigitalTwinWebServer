package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import jakarta.persistence.QueryHint;
import org.jspecify.annotations.NonNull;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.QueryHints;

import static org.hibernate.jpa.HibernateHints.HINT_CACHEABLE;

public interface TagRepository extends JpaRepository<@NonNull Tag, @NonNull Long> {

	@Override
	@QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
	Page<@NonNull Tag> findAll(@NonNull Pageable pageable);
}
